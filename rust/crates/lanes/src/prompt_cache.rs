//! Exact prompt reuse: states are keyed by tokens and canonical decoded
//! intervals through their position.
//!
//! Port of `zig/src/core/prompt_cache.zig` (528 lines). The learned-disk
//! layer (`prompt_imprint.zig`, `prompt_learn.zig`, upstream's `--learn`)
//! and the peer-disk coordination ride later, with the store's optional
//! hooks the shape they fill.

use crate::cache_modes::{self, Span};
use crate::learned_dirs;
use crate::prompt_imprint::Imprint;
use std::any::Any;
use std::sync::Arc;
use tensorfold_core::prompt_rules::Warm;

/// A family's copy of one state. Upstream: `Saved` (prompt_cache.zig:6) —
/// an opaque pointer the family owns; here an owned box the family's
/// `drop_saved` frees.
pub type Saved = Box<dyn Any + Send>;

/// Why a copy failed. Upstream: the error set of the vtable's functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreError {
    /// The live state is not at the mark.
    NotAtMark,
    /// The copy itself failed.
    CopyFailed,
    /// A learned state's file write failed (prompt_learn's `write`).
    WriteFailed,
    /// A learned state's file read failed.
    ReadFailed,
    /// A learned state's deletion failed.
    DeleteFailed,
    /// The restore was refused without a family error (upstream
    /// `error.RestoreRejected`).
    RestoreRejected,
    /// The family's snapshot no longer matches the kept state (upstream
    /// GLM's `error.SnapshotStale`).
    SnapshotStale,
    /// The family does not supply this hook (upstream's `error.Unsupported`).
    Unsupported,
    /// The keep would pass the room other admitted passes promised
    /// (upstream `error.CachePromised`).
    CachePromised,
    /// The keep would evict a state another pass holds or shares
    /// (upstream `error.CacheBorrowed`).
    CacheBorrowed,
    /// Allocation failure (upstream `error.OutOfMemory`; Rust's `Vec` aborts
    /// before returning, kept for the error's name).
    OutOfMemory,
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::NotAtMark => write!(f, "NotAtMark"),
            StoreError::CopyFailed => write!(f, "CopyFailed"),
            StoreError::WriteFailed => write!(f, "WriteFailed"),
            StoreError::ReadFailed => write!(f, "ReadFailed"),
            StoreError::DeleteFailed => write!(f, "DeleteFailed"),
            StoreError::RestoreRejected => write!(f, "RestoreRejected"),
            StoreError::SnapshotStale => write!(f, "SnapshotStale"),
            StoreError::Unsupported => write!(f, "Unsupported"),
            StoreError::CachePromised => write!(f, "CachePromised"),
            StoreError::CacheBorrowed => write!(f, "CacheBorrowed"),
            StoreError::OutOfMemory => write!(f, "OutOfMemory"),
        }
    }
}

/// A restore failure's facts. Upstream: `RestoreDetails`
/// (prompt_cache.zig:112).
pub use crate::prompt_cache_restore::Details as RestoreDetails;
/// Where restore failures go. Upstream: `RestoreLog` (prompt_cache.zig:113);
/// here a safe sink object rather than a raw context and function pointers.
pub use crate::prompt_cache_restore::RestoreSink;
/// The store's restore log: a boxed sink taking the details or the plain
/// report (upstream's optional `Log`).
pub type RestoreLog = Box<dyn RestoreSink>;

/// What a family gives the cache: copies of its state while the prompt pass
/// stands at a chunk end. Upstream: `Snapshots` (prompt_cache.zig:9) — the
/// required four methods, the optional ones defaulted; the learned-disk and
/// peer hooks ride with `--learn`.
pub trait Snapshots {
    /// The most new storage `save` takes at `at` tokens (checked against
    /// the budget before any copy).
    fn bytes(&self, at: u32) -> u64;
    /// Copy the live state after `at` prompt tokens into new storage;
    /// `owner` is the lane core's stream, opaque the way upstream's
    /// `?*anyopaque` is (the family downcasts it to its own stream type).
    fn save(&mut self, owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError>;
    /// Make the live state `saved`'s: the next prompt chunk starts at its
    /// position (the serial host's path; a family whose pass restores
    /// itself errors here — upstream's `error.BackendRestores`).
    fn restore(&mut self, owner: *mut core::ffi::c_void, saved: &Saved)
        -> Result<(), StoreError>;
    /// Free a copy.
    fn drop_saved(&mut self, saved: Saved);
    /// The saved state's opaque pointer, for the backend's own restore
    /// (upstream's `Saved` is the thin pointer itself; the port's Box needs
    /// the family's bridge).
    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void
    where
        Self: Sized;
    /// The storage a kept state holds: new storage up to `bytes`, or the
    /// spare storage it took. Upstream: `charged` (None: `bytes`).
    fn charged(&mut self, _saved: &Saved, at: u32) -> u64 {
        self.bytes(at)
    }
    /// Whether the family supplies `charged` (upstream vtable slot non-null).
    fn has_charged(&self) -> bool {
        false
    }
    /// Free storage the family keeps for later saves, inside the budget.
    /// Upstream: `spare` (None: none).
    fn spare(&mut self) -> u64 {
        0
    }
    /// Free spare storage until at most `room` bytes stay spare.
    /// Upstream: `trim` (None: none).
    fn trim(&mut self, _room: u64) {}
    /// Whether a save at `at` would take spare storage (no new storage).
    /// Upstream: `reuses` (None: never).
    fn reuses(&mut self, _at: u32) -> bool {
        false
    }
    /// Whether the family supplies `spare` (upstream vtable slot non-null).
    fn has_spare(&self) -> bool {
        false
    }
    /// Whether the family supplies `trim` (upstream vtable slot non-null).
    fn has_trim(&self) -> bool {
        false
    }
    /// Whether the family supplies `reuses` (upstream vtable slot non-null).
    fn has_reuses(&self) -> bool {
        false
    }
    /// Write `saved` as learned state `key`, in files of the family's own
    /// under `dir` (None: the family keeps nothing on disk — upstream's
    /// null `write` slot). Upstream: `write` (prompt_cache.zig:41).
    fn write(&mut self, _saved: &Saved, _dir: &str, _key: u64) -> Option<Result<(), StoreError>> {
        None
    }
    /// Read learned state `key` back for a pass at `at` (None: the family
    /// reads none). Upstream: `read`.
    fn read(&mut self, _dir: &str, _key: u64, _at: u32) -> Option<Result<Saved, StoreError>> {
        None
    }
    /// Forget learned state `key`'s files. Upstream: `forget` (null: the
    /// index record alone goes).
    fn forget(&mut self, _dir: &str, _key: u64) {}
    /// The checked deletion the learn path's cleanup wants: the files
    /// gone, an error when they cannot be (None: the family checks
    /// nothing — the cleanup refuses). Upstream: `forget_checked`
    /// (prompt_cache.zig:19).
    fn forget_checked(
        &mut self,
        _dir: &str,
        _key: u64,
    ) -> Option<Result<(), StoreError>> {
        None
    }
    /// The bytes deleting learned state `key` would reclaim (None: the
    /// family cannot say — a missing state cannot promise its bytes).
    /// Upstream: `reclaim`.
    fn reclaim(&mut self, _dir: &str, _key: u64) -> Option<Result<u64, StoreError>> {
        None
    }
    /// Whether the `write` slot stands (upstream: `vtable.write != null`),
    /// the learn path's first check.
    fn writes_learned(&self) -> bool {
        false
    }
    /// Whether the `read` slot stands (upstream: `vtable.read != null`),
    /// the recall path's first check.
    fn reads_learned(&self) -> bool {
        false
    }
    /// The peer rank's disk need for a learned write (None: no peer hook,
    /// upstream's null `peer_need` slot).
    fn peer_need(&mut self, _saved: &Saved, _extra: u64) -> Option<Result<u64, StoreError>> {
        None
    }
    /// The peer rank's reclaim for one learned state (None: no hook).
    fn peer_reclaim(&mut self, _dir: &str, _key: u64) -> Option<Result<u64, StoreError>> {
        None
    }
    /// The peer rank's next other identity after `after` (None: no hook).
    fn peer_other_next(&mut self, _after: Option<u64>) -> Option<Result<Option<u64>, StoreError>> {
        None
    }
    /// The peer rank's bytes for another identity (None: no hook).
    fn peer_other_bytes(&mut self, _id: u64) -> Option<Result<u64, StoreError>> {
        None
    }
    /// The peer rank's recency stamp for another identity (None: no hook).
    fn peer_other_used(&mut self, _id: u64) -> Option<Result<u64, StoreError>> {
        None
    }
    /// The peer rank's removal of another identity (None: no hook).
    fn peer_other_remove(&mut self, _id: u64) -> Option<Result<(), StoreError>> {
        None
    }
    /// The peer rank's reservation for a learned write (None: no hook).
    fn peer_reserve(
        &mut self,
        _saved: &Saved,
        _key: u64,
        _extra: u64,
    ) -> Option<Result<(), StoreError>> {
        None
    }
    /// The peer rank's finish for a learned write reservation (None: no hook).
    fn peer_finish(&mut self, _key: u64, _success: bool) -> Option<Result<(), StoreError>> {
        None
    }
    /// The rows tier's image hooks, when the family lays out kept states as
    /// parts (upstream `vtable.rows`; None: the rows store refuses).
    fn rows_image(&mut self) -> Option<&mut dyn crate::rows_store::RowsImage> {
        None
    }
}

/// The single-rank learned helpers every family shares: the state's own
/// file, `{key}.bin` under the imprint directory. Upstream:
/// `singleReclaim` / `singleForgetChecked` (prompt_cache.zig:11-17).
pub fn single_reclaim(dir: &str, key: u64) -> Result<u64, StoreError> {
    learned_dirs::file_bytes(std::path::Path::new(&state_file(dir, key)))
        .map_err(|_| StoreError::ReadFailed)
}

/// Upstream: `singleForgetChecked` — the acknowledged unlink.
pub fn single_forget_checked(dir: &str, key: u64) -> Result<(), StoreError> {
    learned_dirs::unlink(std::path::Path::new(&state_file(dir, key)))
        .map_err(|_| StoreError::DeleteFailed)
}

fn state_file(dir: &str, key: u64) -> String {
    format!("{dir}/{key:016x}.bin")
}

/// What a family's states depend on beyond their position: the synced
/// `prompt_rules.zig`, already ported in core. Upstream: `Rules`
/// (prompt_cache.zig:59 re-exports `prompt_rules.zig`).
pub use tensorfold_core::prompt_rules::Rules;

/// The request-generation bit marking a continuation turn (upstream
/// `prompt_cache.zig:160  Store.continuation_bit`).
pub const CONTINUATION_BIT: u64 = 1 << 62;

/// What a paged store asks of the backend's pages: who holds each, and how
/// many are free.
///
/// Upstream: `prompt_cache.zig:64  pub const Pages` (its vtable as a trait;
/// the one-page size is the struct's `bytes` field).
pub trait Pages {
    /// Bytes of one page, over every layer.
    fn bytes(&self) -> u64;
    /// One more name of the page.
    fn retain(&mut self, id: u32);
    /// One name fewer.
    fn release(&mut self, id: u32);
    /// How many hold the page: the store counts as one.
    fn holders(&self, id: u32) -> u32;
    /// Pages free and not promised to a stream.
    fn available(&self) -> usize;
    /// `out.len` free pages the store holds itself, reclaiming first (a
    /// checkpoint's copies); false: none.
    fn hold(&mut self, _out: &mut [u32]) -> bool {
        false
    }
}

/// One kept state. Upstream: `Entry` (prompt_cache.zig:77).
pub struct Entry {
    /// The entry's identity: stable across evictions, the pointer upstream's
    /// lookups hand around.
    pub id: u64,
    /// The store's count when it was kept: names it while no lookup borrows
    /// it (reborrow). Upstream: `prompt_cache.zig:107  serial`.
    pub serial: u64,
    /// The state's tokens and `lookahead` more.
    pub tokens: Vec<u32>,
    /// The request salt under which the state was kept; masked key words
    /// alone are not a tenant identity. Upstream: `prompt_cache.zig:89`.
    pub salt: Option<u64>,
    /// Canonical row arithmetic through at, excluding lookahead.
    pub decode_spans: Vec<Span>,
    pub at: u32,
    pub saved: Saved,
    pub bytes: u64,
    /// The length of the prompt that kept it: a later turn's is longer.
    pub born: u32,
    /// The store's clock at its last keep or resume.
    pub used: u64,
    /// Bounded decayed-resume policy metadata, separate from dashboard
    /// history. Upstream: `prompt_cache.zig:97  resume_credit`.
    pub resume_credit: u8,
    /// The last prompt that kept or resumed it.
    pub last: Vec<u32>,
    /// Kept at a shared system block's cut: other conversations resume it,
    /// so its own never supersedes it.
    pub shared: bool,
    /// Wall-clock created and last-use times and resumes: the dashboard,
    /// never eviction (`used` orders that).
    pub seen: Seen,
    /// Resumed again after a later prompt kept a longer state extending it:
    /// never superseded.
    pub branched: bool,
    /// Selected as a rewind: a reply born with this request does not
    /// supersede it. Upstream: `prompt_cache.zig:100  rewind`.
    pub rewind: bool,
    /// Any kept state at a ladder position: once superseded, goes after
    /// other copies but before any newest state.
    /// Upstream: `prompt_cache.zig:102  intermediate`.
    pub intermediate: bool,
    /// Live extensions born no earlier, by entry id. Upstream: `ext`
    /// (`prompt_cache.zig:108`), maintained by `prompt_cache_policy::link`.
    pub ext: Vec<u64>,
    /// Outstanding lookups: released by resumed or release, never evicted
    /// while borrowed.
    pub borrowers: u32,
    /// The images overlapping its rows, at prompt positions.
    pub images: Vec<crate::cache_images::Identity>,
    /// The image frame its rows were computed under.
    pub image_frame: u32,
    /// This conversation prefix already named its image-only RAM retention.
    pub image_noted: bool,
    /// Dropped (a failed restore, a peer's refusal): a later lookup says so.
    pub expired: bool,
    /// Why it left the cache, for the miss ring.
    pub removed_as: crate::prompt_cache_miss::Reason,
    /// Why its removal tells a later miss (upstream `gone`, the why ring's
    /// reason: set where `expired` is, evicted by default).
    pub gone: crate::why::Reason,
}

impl tensorfold_core::prompt_cache_fork::ForkEntry for Entry {
    fn expired(&self) -> bool {
        self.expired
    }
    fn salt(&self) -> Option<u64> {
        self.salt
    }
    fn last(&self) -> &[u32] {
        &self.last
    }
}

/// An entry's wall-clock times and resumes: shown on the dashboard, never read
/// by eviction.
///
/// Upstream: `prompt_cache_status.zig:11  pub const Seen` (its name stem
/// waits on the disk tier).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    /// The state's name stem: its `.st` file's name when the store keeps it
    /// on disk.
    pub id: [u8; 16],
    pub created_ms: i64,
    pub last_ms: i64,
    pub hits: u64,
}

impl Seen {
    /// A new entry's times.
    ///
    /// Upstream: `prompt_cache_status.zig:17  pub fn now`.
    pub fn now() -> Seen {
        let t = wall_ms();
        Seen { created_ms: t, last_ms: t, ..Seen::default() }
    }

    /// A new entry's times, and its disk-tier name (no tier: an empty
    /// identity); hashed only for the dashboard.
    ///
    /// Upstream: `prompt_cache_status.zig:23  pub fn of` (the tier's own
    /// keying waits on the disk module).
    pub fn of(tokens: &[u32], spans: &[Span], at: u32, named: bool) -> Seen {
        let mut out = Seen::now();
        if !named {
            return out;
        }
        use tensorfold_core::rows_chain::{self, Keying};
        out.id = rows_chain::stem(rows_chain::state(
            Keying { identity: 0, block: 0, ..Keying::default() },
            tokens,
            spans,
            &[],
            at,
        ));
        out
    }

    /// A keep of the same state again: its last use moves, the store's clock
    /// passes through.
    ///
    /// Upstream: `prompt_cache_status.zig:35  pub fn touch`.
    pub fn touch(&mut self, clock: u64) -> u64 {
        self.last_ms = wall_ms();
        clock
    }

    /// A resume: counted, and its last use moves.
    ///
    /// Upstream: `prompt_cache_status.zig:41  pub fn hit`.
    pub fn hit(&mut self, clock: u64) -> u64 {
        self.hits += 1;
        self.touch(clock)
    }
}

/// Wall-clock milliseconds since the epoch (upstream `rows_io.zig  wallMs`).
fn wall_ms() -> i64 {
    tensorfold_core::rows_io::wall_ms()
}

/// Upstream: `Counts` (prompt_cache.zig:82).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub hits: u64,
    pub misses: u64,
    pub kept: u64,
    pub evicted: u64,
    pub refused: u64,
    pub failed: u64,
    /// Marks the reservation guard trimmed (upstream `trimmed`).
    pub trimmed: u64,
    /// Lookups that failed (prompt_cache_lookup_log.zig).
    pub lookup_failed: u64,
}

/// Where a prompt pass starts and where it stops to keep its state (marks
/// sorted). Upstream: `Plan` (prompt_cache.zig:84).
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub from: u32,
    pub marks: Vec<u32>,
    /// The lookup's miss reason, diagnostics only (upstream `miss`,
    /// prompt_cache.zig:115).
    pub miss: Option<crate::prompt_cache_miss::Miss>,
    /// Why the lookup resumed no deeper (upstream `why`, #3686).
    pub why: crate::why::Why,
}

/// The entry a backend restores itself (None: the pass starts at 0) and the
/// pass's marks. Upstream: `Lookup` (prompt_cache.zig:86).
#[derive(Clone, Debug, Default)]
pub struct Lookup {
    pub entry: Option<u64>,
    pub marks: Vec<u32>,
    /// The lookup's miss reason, diagnostics only (upstream `miss`,
    /// prompt_cache.zig:117).
    pub miss: Option<crate::prompt_cache_miss::Miss>,
    /// Why the lookup resumed no deeper (upstream `why`, #3686).
    pub why: crate::why::Why,
}

/// The exact-prompt-reuse store. Upstream: `Store` (prompt_cache.zig:88).
pub struct Store<F: Snapshots> {
    pub(crate) family: F,
    pub(crate) rules: Rules,
    pub(crate) budget: u64,
    /// The current request identity, scoped around lookup and keep.
    /// Upstream: `prompt_cache.zig:123  salt`.
    pub salt: Option<u64>,
    /// `Request.message_starts`, scoped around lookup.
    /// Upstream: `prompt_cache.zig:124  message_starts`.
    pub message_starts: Vec<u32>,
    /// What refusing a state past the whole budget adds: the setting that
    /// keeps it otherwise. Upstream: `prompt_cache.zig:152  over`.
    pub over: String,
    /// One sink for restore failures, with their classification captured
    /// before releasing the final borrow. Upstream: `prompt_cache.zig:125
    /// restore_log`.
    pub restore_log: Option<RestoreLog>,
    pub(crate) held: u64,
    pub(crate) clock: u64,
    pub(crate) entries: Vec<Entry>,
    /// ``--learn``: shared cuts' states on disk, read back by later
    /// sessions and servers (prompt_cache.zig:106). Upstream's store
    /// borrows the host's; the port's owns it, `imprint` the observation.
    pub(crate) imprint: Option<Imprint>,
    pub counts: Counts,
    /// Failed lookups since the last that succeeded
    /// (prompt_cache_lookup_log.zig).
    pub lookup_failing: u64,
    /// The tokens of recently planned shared cuts, hashed (at most
    /// SHARED_KEYS).
    shared_keys: Vec<u64>,
    /// The entries by position, longest first; equal positions keep
    /// insertion order (ids, since the entries are values).
    pub by_position: Vec<u64>,
    /// Recently removed states: a later miss says "evicted" not "cold".
    pub ring: crate::prompt_cache_miss::Ring,
    /// The family's image frame: it can affect text rows before the first
    /// image.
    pub image_frame: u32,
    /// The request's images while a lookup or keep is scoped (upstream
    /// `image_query`; owned identities so the store keeps no borrow).
    pub image_query: Option<Vec<crate::cache_images::Identity>>,
    /// States removed or refused lately, read only to name a later miss's
    /// reason (upstream `gone`, #3686).
    pub gone: crate::prompt_cache_why::Gone,
    /// Each miss reason's count, in the status record's order.
    pub miss_counts: [u64; tensorfold_core::engine_status::MISS_REASON_NAMES.len()],
    /// Memory pressure: lookups plan no marks and keeps refuse, so no new
    /// state is kept.
    pub hold: bool,
    /// The per-request pressure report's rate-limit state (upstream
    /// `prompt_cache.zig:151  report_state`).
    pub report_state: crate::prompt_cache_report::State,
    /// The last lookup's rewind state (0: none); hosts keep a pass's states
    /// before the next lookup.
    pub(crate) active_rewind_at: u32,
    /// The selected rewind prefix, so interleaved keeps tag only its token
    /// path. Upstream: `prompt_cache.zig:144  active_rewind_key`.
    pub(crate) active_rewind_key: u64,
    /// The last lookup's rewind prefix was a recent one (a repeating
    /// client). Upstream: `prompt_cache.zig:145  active_rewind_repeat`.
    pub(crate) active_rewind_repeat: bool,
    /// Recently served prompts' hashes: only a repeat mark hint
    /// (upstream `prompt_cache.zig:156  repeat_log`).
    pub repeat_log: crate::prompt_cache_repeat::Log,
    /// The last 16 rewind prefixes; a repeat leaves a hole and moves to the
    /// cursor. Upstream: `prompt_cache.zig:146  recent_rewinds`.
    pub(crate) recent_rewinds: [u64; 16],
    recent_next: u8,
    /// Scoped to an admission lookup: protects the states other passes
    /// resume and promises the room this pass's endpoint and rewind need.
    /// Upstream: `prompt_cache.zig:149  reservation_guard`.
    pub(crate) reservation_guard: Option<crate::prompt_cache_reserve::Guard>,
    /// An allocation failure left the extension links incomplete: `extended`
    /// scans. Upstream: `prompt_cache.zig:148  links_lost`.
    pub(crate) links_lost: bool,
    /// A new state may evict only its own conversation's states
    /// (`prompt_cache_others.zig`). Upstream: `prompt_cache.zig:153`.
    pub(crate) keep_others: bool,
    /// The optional bounded-resume eviction policy (`prompt_cache_decay.zig`).
    /// Upstream: `prompt_cache.zig:154  eviction`.
    pub(crate) eviction: crate::prompt_cache_decay::Policy,
    /// The last resume's carried credit to a later keep on its prefix.
    /// Upstream: `prompt_cache.zig:155  resume_carry`.
    pub(crate) resume_carry: crate::prompt_cache_decay::Credit,
    /// The next entry's id.
    pub(crate) next_id: u64,
    /// Entries kept so far: the next one's serial. Upstream:
    /// `prompt_cache.zig:134  serials`.
    pub(crate) serials: u64,
    /// States kept at most (a family's snapshot slots, one a state).
    pub(crate) most: usize,
    /// Monotonic request generation counter for cadence turn deduplication.
    pub(crate) next_request: u64,
    /// Current request generation scoped around keeps (0: mint per standalone
    /// keep).
    pub(crate) request_gen: u64,
    /// The rows disk tier, when attached (`--learn-conversations`).
    pub(crate) disk: Option<crate::rows_store::Rows>,
    /// #2349: each handover scope's own store, carved from this shared store
    /// (engine thread only; upstream's `LaneHost.scoped`).
    pub(crate) scoped: crate::handover_stores::Stores<F>,
}

const SHARED_KEYS: usize = 64;

impl<F: Snapshots> Store<F> {
    /// Upstream: `init` (prompt_cache.zig:100).
    pub fn new(family: F, rules: Rules, budget: u64) -> Store<F> {
        Store {
            family,
            rules,
            budget,
            salt: None,
            message_starts: Vec::new(),
            over: String::new(),
            restore_log: None,
            held: 0,
            clock: 0,
            entries: Vec::new(),
            imprint: None,
            counts: Counts::default(),
            lookup_failing: 0,
            shared_keys: Vec::new(),
            by_position: Vec::new(),
            ring: crate::prompt_cache_miss::Ring::default(),
            image_frame: 0,
            image_query: None,
            gone: crate::prompt_cache_why::Gone::default(),
            miss_counts: [0; tensorfold_core::engine_status::MISS_REASON_NAMES.len()],
            hold: false,
            report_state: crate::prompt_cache_report::State::default(),
            active_rewind_at: 0,
            active_rewind_key: 0,
            active_rewind_repeat: false,
            repeat_log: crate::prompt_cache_repeat::Log::default(),
            recent_rewinds: [0; 16],
            recent_next: 0,
            reservation_guard: None,
            links_lost: false,
            keep_others: false,
            eviction: crate::prompt_cache_decay::from_env(),
            resume_carry: crate::prompt_cache_decay::Credit::default(),
            next_id: 0,
            serials: 0,
            most: usize::MAX,
            next_request: 0,
            request_gen: 0,
            disk: None,
            scoped: crate::handover_stores::Stores::new(),
        }
    }

    /// Notes a served prompt in the repeat log under the store's rules
    /// (upstream `lane_host.zig:485` `store.repeat_log.note`).
    pub fn note_repeat(&mut self, tokens: &[u32]) {
        let min = self.rules.repeat_min;
        self.repeat_log.note(min, tokens);
    }

    /// The live scope store index for `scope`, if any (#2349).
    pub fn scoped_slot(&self, scope: u64) -> Option<usize> {
        self.scoped
            .slots
            .iter()
            .position(|s| s.scope == scope && !s.dropped)
    }
    pub fn scoped_dropped(&self, idx: usize) -> bool {
        self.scoped.slots.get(idx).is_none_or(|s| s.dropped)
    }
    pub fn scoped_gone(&self, idx: usize) -> bool {
        self.scoped.slots.get(idx).is_none_or(|s| s.gone())
    }
    pub fn scoped_acquire(&mut self, idx: usize) {
        if let Some(s) = self.scoped.slots.get_mut(idx) {
            crate::handover_stores::Stores::acquire(s);
        }
    }
    pub fn scoped_release(&mut self, idx: usize) {
        let mut scoped = std::mem::take(&mut self.scoped);
        scoped.release(self, idx);
        self.scoped = scoped;
    }
    #[allow(clippy::too_many_arguments)]
    pub fn scoped_lookup(
        &mut self,
        idx: usize,
        prompt: &[u32],
        born: u32,
        history_len: u32,
        rewind_len: u32,
        user_end: u32,
        message_starts: &[u32],
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
        frame: u32,
    ) -> Lookup {
        let slot = &mut self.scoped.slots[idx];
        let previous = std::mem::replace(&mut slot.store.message_starts, message_starts.to_vec());
        let l = slot.store.lookup_user_frame(
            prompt, born, history_len, rewind_len, user_end, shared, starts, spans, images, frame,
        );
        slot.store.message_starts = previous;
        l
    }
    pub fn scoped_saved_ptr(&mut self, idx: usize, id: u64) -> *mut core::ffi::c_void {
        let slot = &mut self.scoped.slots[idx];
        let e = slot
            .store
            .entries
            .iter()
            .find(|e| e.id == id)
            .expect("the looked-up entry");
        F::saved_ptr(&e.saved)
    }
    pub fn scoped_entry_at(&self, idx: usize, id: u64) -> u32 {
        self.scoped.slots[idx]
            .store
            .entries
            .iter()
            .find(|e| e.id == id)
            .map_or(0, |e| e.at)
    }
    pub fn scoped_counts_kept(&self, idx: usize) -> u64 {
        self.scoped.slots[idx].store.counts.kept
    }
    pub fn scoped_resumed(&mut self, idx: usize, id: u64, prompt: &[u32], ok: bool) {
        self.scoped_resumed_with_reason(
            idx,
            id,
            prompt,
            (!ok).then_some(StoreError::RestoreRejected),
        );
    }
    /// `scoped_resumed` preserving the backend's refusal reason
    /// (`lane_job.zig:122`).
    pub fn scoped_resumed_with_reason(
        &mut self,
        idx: usize,
        id: u64,
        prompt: &[u32],
        failure: Option<StoreError>,
    ) {
        self.scoped.slots[idx]
            .store
            .resumed_with_reason(id, prompt, failure);
    }
    pub fn scoped_release_entry(&mut self, idx: usize, id: u64) {
        self.scoped.slots[idx].store.release(id);
    }
    #[allow(clippy::too_many_arguments)]
    pub fn scoped_keep_born_frame(
        &mut self,
        idx: usize,
        prompt: &[u32],
        born: u32,
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
        frame: u32,
    ) -> bool {
        self.scoped.slots[idx]
            .store
            .keep_born_frame(prompt, born, at, owner, starts, spans, images, frame)
    }
    pub fn scoped_mark_lost(&mut self, idx: usize) {
        self.scoped.slots[idx].lost = true;
    }

    /// The store learns its shared cuts to `imprint`
    /// (metal.zig:175's `store.imprint = &h.learned`).
    pub fn with_imprint(mut self, imprint: Imprint) -> Store<F> {
        self.imprint = Some(imprint);
        self
    }

    /// The learned states, for observation and the host's own checks.
    pub fn imprint(&self) -> Option<&Imprint> {
        self.imprint.as_ref()
    }

    /// The learned states, mutable (the host's admission wiring).
    pub fn imprint_mut(&mut self) -> Option<&mut Imprint> {
        self.imprint.as_mut()
    }

    /// The family, for the host that saves and restores through the store.
    pub fn family_mut(&mut self) -> &mut F {
        &mut self.family
    }

    /// The rules the store keeps.
    pub fn rules(&self) -> &Rules {
        &self.rules
    }

    /// The kept states, in keep order (upstream's `s.entries.items`).
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The storage the kept states hold (upstream's `s.held`).
    pub fn held(&self) -> u64 {
        self.held
    }

    /// The budget the store keeps inside.
    pub fn budget(&self) -> u64 {
        self.budget
    }

    /// How many shared cuts the store noted.
    pub fn shared_keys_len(&self) -> usize {
        self.shared_keys.len()
    }

    /// One entry by its id (upstream's pointer).
    pub fn entry(&self, id: u64) -> &Entry {
        self.entries
            .iter()
            .find(|e| e.id == id)
            .expect("the looked-up entry")
    }

    /// The rules, mutable for the tests' flips.
    pub fn rules_mut(&mut self) -> &mut Rules {
        &mut self.rules
    }

    /// Set or clear the reservation guard (the admission lookup scopes it).
    pub fn set_reservation_guard(
        &mut self,
        guard: Option<crate::prompt_cache_reserve::Guard>,
    ) {
        self.reservation_guard = guard;
    }

    /// The family's bytes for one state at `at` (upstream's `family.vtable.bytes`).
    pub fn bytes(&self, at: u32) -> u64 {
        self.family.bytes(at)
    }

    /// The budget, mutable for the host's dynamic cache sizing.
    pub fn set_budget(&mut self, budget: u64) {
        self.budget = budget;
    }

    /// The most states kept, mutable for the host's snapshot-slot cap.
    pub fn set_most(&mut self, most: usize) {
        self.most = most;
    }

    /// States kept at most.
    pub fn most(&self) -> usize {
        self.most
    }

    /// Whether a new state may evict only its own conversation's states.
    pub fn keep_others(&self) -> bool {
        self.keep_others
    }

    /// Turn the keep-others rule on or off.
    pub fn set_keep_others(&mut self, on: bool) {
        self.keep_others = on;
    }

    /// Whether lookups plan no marks and keeps refuse under memory pressure.
    pub fn hold(&self) -> bool {
        self.hold
    }

    /// Set the memory-pressure hold flag (upstream `store.hold`).
    pub fn set_hold(&mut self, hold: bool) {
        self.hold = hold;
    }

    /// The store's clock (upstream `store.clock`).
    pub fn clock(&self) -> u64 {
        self.clock
    }

    /// The request generation shared by prompt and reply-end keeps.
    pub fn request_gen(&self) -> u64 {
        self.request_gen
    }

    /// Set the shared request generation.
    pub fn set_request_gen(&mut self, generation: u64) {
        self.request_gen = generation;
    }

    /// Whether a reservation guard is active.
    pub fn reservation_guard_active(&self) -> bool {
        self.reservation_guard.is_some()
    }

    /// The active reservation guard.
    pub fn reservation_guard(&self) -> Option<&crate::prompt_cache_reserve::Guard> {
        self.reservation_guard.as_ref()
    }


    /// Simulate an allocation failure that left the extension links
    /// incomplete (upstream's `links_lost` fault walk).
    #[cfg(test)]
    pub(crate) fn set_links_lost(&mut self, lost: bool) {
        self.links_lost = lost;
    }

    /// The first position in `by_position` whose state is shorter than `at`
    /// (the list runs longest first).
    ///
    /// Upstream: `prompt_cache_index.zig:36  fn below`.
    fn below(&self, at: u32) -> usize {
        let mut lo = 0;
        let mut hi = self.by_position.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.entry(self.by_position[mid]).at >= at {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// The entry `id` in the position index, after every state as long.
    ///
    /// Upstream: `prompt_cache_index.zig:20  fn add`.
    pub(crate) fn index_add(&mut self, id: u64) {
        self.serials += 1;
        let serial = self.serials;
        if let Some(e) = self.entries.iter_mut().find(|e| e.id == id) {
            e.serial = serial; // every entry the store holds is named, never 0
        }
        let at = self.entry(id).at;
        let i = self.below(at);
        self.by_position.insert(i, id);
    }

    pub(crate) fn remove(&mut self, i: usize) {
        debug_assert_eq!(self.entries[i].borrowers, 0, "an evicted entry is not borrowed");
        let id = self.entries[i].id;
        if let Some(at) = self.by_position.iter().position(|x| *x == id) {
            self.by_position.remove(at);
        }
        self.ring.note(&self.entries[i].tokens, self.entries[i].at, self.entries[i].removed_as);
        // Clear and failed restores must not publish invalid state; backend
        // expiry is still spillable.
        let evict = !self.entries[i].expired
            || self.entries[i].removed_as == crate::prompt_cache_miss::Reason::Expired;
        if evict && self.disk.is_some() {
            let Store { disk, family, entries, .. } = self;
            if let Some(r) = disk.as_mut() {
                crate::rows_write::evicted(r, family, entries, &entries[i]);
            }
        }
        let e = self.entries.remove(i);
        crate::prompt_cache_policy::unlink(self, id);
        self.held = self.held.saturating_sub(e.bytes);
        if let Some(r) = self.disk.as_mut() {
            crate::rows_write::dropped(r, &e);
        }
        let key = crate::prompt_cache_why::entry_key(&e);
        self.gone.note(&e.tokens, e.at, key, e.gone);
        self.family.drop_saved(e.saved);
    }

    /// The family's free storage kept for later saves.
    pub fn spare(&mut self) -> u64 {
        self.family_spare()
    }

    /// What the budget leaves past the kept states and the spare storage.
    /// Upstream: `room` (prompt_cache.zig:116).
    pub fn room(&mut self) -> u64 {
        self.budget
            .saturating_sub(self.held)
            .saturating_sub(self.family_spare())
    }

    /// A kept state takes `extra` bytes more (a family's copied-in share)
    /// within the budget; never evicts, because a prompt pass is under way.
    /// `saved` is the family's owned snapshot the entry holds.
    /// Upstream: `prompt_cache.zig:208  pub fn grow`.
    pub fn grow(&mut self, saved: &Saved, extra: u64) -> bool {
        let target = F::saved_ptr(saved) as usize;
        self.grow_ptr(target, extra)
    }

    /// `grow` keyed by the saved state's opaque pointer (`F::saved_ptr`), for
    /// a caller that holds the pointer value rather than `&Saved` (the
    /// `CacheStore` face).
    pub fn grow_ptr(&mut self, target: usize, extra: u64) -> bool {
        let Some(i) = self.entries.iter().position(|e| {
            !e.expired && !e.tokens.is_empty() && F::saved_ptr(&e.saved) as usize == target
        }) else {
            return false;
        };
        if extra > self.room() {
            return false;
        }
        self.entries[i].bytes += extra;
        self.held += extra;
        true
    }

    /// Kept states free their storage, least valuable first and never
    /// `restoring`, until `fits(held)` (false: never). `restoring` is the
    /// opaque saved pointer the pass restores (`F::saved_ptr`), as upstream's
    /// `Saved` value is.
    /// Upstream: `prompt_cache.zig:246  pub fn giveBack`.
    pub fn give_back(
        &mut self,
        restoring: Option<usize>,
        prompt: &[u32],
        mut fits: impl FnMut(u64) -> bool,
    ) -> bool {
        self.collect_expired();
        while !fits(self.held) {
            let skip = restoring.and_then(|target| {
                self.entries
                    .iter()
                    .find(|e| F::saved_ptr(&e.saved) as usize == target)
                    .map(|e| e.id)
            });
            let Some(victim) = self.victim_but(skip, prompt, prompt.len() as u32) else {
                return false;
            };
            self.remove(victim);
            self.counts.evicted += 1;
        }
        true
    }

    /// One log line after a prompt pass: where it resumed, how many states it
    /// kept, and what the store holds. Upstream: `prompt_cache.zig:575
    /// pub const report = prompt_cache_report.report`.
    pub fn report(&mut self, prompt: usize, from: u32, kept: u64, now: i128) {
        crate::prompt_cache_report::report(self, prompt, from, kept, now);
    }

    /// Whether a state at `at` may start or end a prompt pass: anywhere, or
    /// a chunk start for planned families. Upstream: `usable`.
    pub(crate) fn usable(&self, at: u32, starts: &[u32]) -> bool {
        at > 0 && (!self.rules.planned || self.start_at(starts, at) == at)
    }

    /// The chunk start at or before `at`: the request's, else the family's
    /// grid (0 when none). Upstream: `startAt`.
    fn start_at(&self, starts: &[u32], at: u32) -> u32 {
        if starts.is_empty() && self.rules.grid > 0 {
            return at - at % self.rules.grid;
        }
        floor_start(starts, at)
    }

    /// The latest kept state this prompt can resume at `at` or under
    /// min_gap before it (None: none). Upstream: `keptNear`.
    fn kept_near(
        &self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
        at: u32,
    ) -> Option<u32> {
        let mut best: Option<u32> = None;
        for e in &self.entries {
            if e.expired
                || e.salt != self.salt
                || e.at > at
                || at.saturating_sub(e.at) >= self.rules.min_gap
                || e.tokens.len() > prompt.len()
                || !self.usable(e.at, starts)
            {
                continue;
            }
            if prompt[..e.tokens.len()] != e.tokens[..]
                || !cache_modes::equal(&e.decode_spans, spans, e.at)
                || !self.images_match(e)
            {
                continue;
            }
            if best.is_none_or(|b| e.at > b) {
                best = Some(e.at);
            }
        }
        best
    }

    /// Find the longest kept token prefix with matching canonical spans
    /// through its position, leaving at least one row.
    ///
    /// Upstream: `prompt_cache.zig:281  pub const find = index.find`, walking
    /// the position index longest first; the first match is the scan's
    /// winner (equal positions in insertion order).
    pub fn find(&self, prompt: &[u32], starts: &[u32], spans: &[Span]) -> Option<u64> {
        let first = self.below(prompt.len() as u32);
        for &id in &self.by_position[first..] {
            let e = self.entry(id);
            if e.expired
                || e.salt != self.salt
                || e.tokens.len() > prompt.len()
                || e.at >= prompt.len() as u32
                || !self.usable(e.at, starts)
            {
                continue;
            }
            let n = e.tokens.len();
            if prompt[n - 1] != e.tokens[n - 1] || prompt[..n] != e.tokens[..] {
                continue;
            }
            if !cache_modes::equal(&e.decode_spans, spans, e.at) || !self.images_match(e) {
                continue;
            }
            return Some(id);
        }
        None
    }

    /// Whether the pass keeping at `at` would serve this prompt (its kept
    /// `kept` tokens and spans cover the prompt through `at`).
    ///
    /// Upstream: `prompt_cache.zig:281  pub fn wouldServe`.
    pub fn would_serve(
        &self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
        kept: &[u32],
        kept_spans: &[Span],
        at: u32,
    ) -> bool {
        let n = at as usize + self.rules.lookahead as usize;
        if at as usize >= prompt.len()
            || n > prompt.len()
            || n > kept.len()
            || !self.usable(at, starts)
        {
            return false;
        }
        prompt[..n] == kept[..n]
            && cache_modes::equal(kept_spans, spans, at)
    }

    /// The entry's images are this store's scoped query under its
    /// frame (upstream `images.matches(s, e)`).
    pub(crate) fn images_match(&self, e: &Entry) -> bool {
        crate::cache_images::matches_ids(
            e,
            self.image_query.as_deref().unwrap_or(&[]),
            self.image_frame,
        )
    }

    /// Restore the longest prefix matching tokens and canonical spans, then
    /// plan prompt-cache marks. Upstream: `begin`.
    pub fn begin(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        shared: &[u32],
        starts: &[u32],
        owner: *mut core::ffi::c_void,
        spans: &[Span],
    ) -> Plan {
        self.begin_rewind(prompt, history_len, 0, shared, starts, owner, spans)
    }

    /// `begin`, also keeping a state before the latest user message
    /// (`rewind_len`, 0: none) that its edits resume. Upstream:
    /// `beginRewind` (prompt_cache.zig:146) — the argument count upstream's
    /// own.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_rewind(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        rewind_len: u32,
        shared: &[u32],
        starts: &[u32],
        owner: *mut core::ffi::c_void,
        spans: &[Span],
    ) -> Plan {
        self.begin_user(prompt, history_len, rewind_len, 0, shared, starts, owner, spans)
    }

    /// `begin` with a known end of the latest user message, for its optional
    /// interior state (0: unknown). Upstream: `beginUser` (prompt_cache.zig:167).
    #[allow(clippy::too_many_arguments)]
    pub fn begin_user(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        rewind_len: u32,
        user_end: u32,
        shared: &[u32],
        starts: &[u32],
        owner: *mut core::ffi::c_void,
        spans: &[Span],
    ) -> Plan {
        let born = prompt.len() as u32;
        let mut l = self.lookup_user_at(
            prompt, born, history_len, rewind_len, user_end, shared, starts, spans, true,
        );
        // The first lookup's marks, kept for the pass from the start if no
        // shorter kept state resumes.
        let mut fresh_marks: Option<Vec<u32>> = None;
        let mut refused_restore = false;
        while let Some(id) = l.entry {
            let saved = self
                .entries
                .iter()
                .find(|e| e.id == id)
                .map(|e| &e.saved)
                .expect("the looked-up entry");
            let restored = self.family.restore(owner, saved);
            match restored {
                Ok(()) => {
                    let at = self.entry(id).at; // read before the reserve may evict the entry
                    self.resumed_with_reason(id, prompt, None);
                    let endpoint = crate::prompt_cache_reserve::endpoint_for(
                        self, prompt, at, history_len, starts, spans,
                    );
                    self.reserve(prompt, prompt.len() as u32, None, &l.marks, spans, endpoint);
                    return Plan {
                        from: at,
                        marks: l.marks,
                        miss: l.miss,
                        why: l.why,
                    };
                }
                Err(err) => {
                    // A refused state is dropped, then the next shorter RAM
                    // state is tried before the pass from the start.
                    if fresh_marks.is_none() {
                        fresh_marks = Some(std::mem::take(&mut l.marks));
                    }
                    self.resumed_with_reason(id, prompt, Some(err));
                    refused_restore = true;
                    l = self.lookup_user_at(
                        prompt, born, history_len, rewind_len, user_end, shared, starts, spans,
                        false,
                    );
                }
            }
        }
        let marks_ = fresh_marks.unwrap_or(l.marks);
        if refused_restore
            && let Some(m) = l.miss.as_mut()
        {
            // a state was chosen and its restore refused
            m.reason = crate::prompt_cache_miss::Reason::RestoreFailed;
        }
        let endpoint =
            crate::prompt_cache_reserve::endpoint_for(self, prompt, 0, history_len, starts, spans);
        self.reserve(prompt, prompt.len() as u32, None, &marks_, spans, endpoint);
        Plan {
            from: 0,
            marks: marks_,
            miss: l.miss,
            why: l.why,
        }
    }

    /// Look up canonical-span state and marks without restoring; the caller
    /// later reports resumed. Upstream: `lookup`.
    pub fn lookup(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Lookup {
        self.lookup_rewind(prompt, history_len, 0, shared, starts, spans)
    }

    /// `lookup` plus a rewind state on the starts or grid; a state kept
    /// under min_gap before it serves instead. Upstream: `lookupRewind`
    /// (prompt_cache.zig:196).
    pub fn lookup_rewind(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        rewind_len: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Lookup {
        let born = prompt.len() as u32;
        self.lookup_user(prompt, born, history_len, rewind_len, 0, shared, starts, spans)
    }

    /// `lookupRewind` with an explicit last-user end: history may also
    /// include later tool or assistant messages. Upstream: `lookupUser`
    /// (`cache_images.zig:37`) over `lookupUserAt`.
    #[allow(clippy::too_many_arguments)]
    pub fn lookup_user(
        &mut self,
        prompt: &[u32],
        born: u32,
        history_len: u32,
        rewind_len: u32,
        user_end: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Lookup {
        self.lookup_user_at(
            prompt, born, history_len, rewind_len, user_end, shared, starts, spans, true,
        )
    }

    /// `lookupUser`; with `disk` false only RAM states (a retry after a
    /// refusal must not recall the refused one). Upstream: `lookupUserAt`
    /// (`prompt_cache.zig:241`).
    #[allow(clippy::too_many_arguments)]
    fn lookup_user_at(
        &mut self,
        prompt: &[u32],
        born: u32,
        history_len: u32,
        rewind_len: u32,
        user_end: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
        disk: bool,
    ) -> Lookup {
        if disk {
            self.next_request += 1;
            self.request_gen = self.next_request;
        }
        self.resume_carry = crate::prompt_cache_decay::Credit::default();
        self.collect_expired();
        let endpoint = if self.rules.planned {
            self.start_at(starts, history_len)
        } else {
            history_len
        };
        let rewind = if self.rules.planned {
            self.start_at(starts, rewind_len.saturating_sub(self.rules.lookahead))
        } else {
            crate::prompt_message_starts::rewind(self, rewind_len)
                .saturating_sub(self.rules.lookahead)
        };
        let endpoint_bytes = if endpoint > 0
            && (endpoint < prompt.len() as u32
                || (self.rules.warm != Warm::Off && endpoint == prompt.len() as u32))
            && endpoint + self.rules.lookahead <= prompt.len() as u32
        {
            self.family.bytes(endpoint)
        } else {
            0
        };
        let rewind_bytes = if rewind > 0
            && rewind < prompt.len() as u32
            && rewind + self.rules.lookahead <= prompt.len() as u32
            && self.usable(rewind, starts)
        {
            self.family.bytes(rewind)
        } else {
            0
        };
        let priority_bytes = if endpoint_bytes <= self.budget {
            endpoint_bytes
        } else {
            0
        };
        self.active_rewind_at = if prompt.len() >= self.rules.min_prompt as usize
            && rewind_bytes > 0
            && rewind != endpoint
            && rewind_bytes <= self.budget.saturating_sub(priority_bytes)
        {
            rewind
        } else {
            0
        };
        if self.active_rewind_at > 0 {
            if let Some(at) = self.kept_near(prompt, starts, spans, self.active_rewind_at) {
                // A state kept under min_gap before it is the rewind state:
                // no new copy
                self.active_rewind_at = at;
            }
        }
        let end = (self.active_rewind_at as usize) + (self.rules.lookahead as usize);
        self.active_rewind_key = if self.active_rewind_at > 0 && end <= prompt.len() {
            Self::shared_key(&prompt[..end])
        } else {
            0
        };
        if self.active_rewind_at > 0 {
            let active = self.active_rewind_at;
            let ids: Vec<u64> = self
                .entries
                .iter()
                .filter(|kept| {
                    !kept.expired
                        && kept.salt == self.salt
                        && kept.at == active
                        && kept.tokens.len() <= prompt.len()
                        && kept.tokens[..] == prompt[..kept.tokens.len()]
                        && cache_modes::equal(&kept.decode_spans, spans, kept.at)
                        && self.images_match(kept)
                })
                .map(|kept| kept.id)
                .collect();
            for id in ids {
                if let Some(e) = self.entries.iter_mut().find(|e| e.id == id) {
                    e.rewind = true;
                }
            }
        }
        let found = self.find(prompt, starts, spans);
        // A learned state on disk, longer than what memory holds
        // (prompt_cache.zig:427's recall), then the rows disk tier's recall.
        let e = if disk {
            let via_imprint = self.recall_imprint(prompt, starts, spans, found);
            if self.disk.is_some() {
                crate::rows_read::recall(
                    self,
                    prompt,
                    born,
                    starts,
                    spans,
                    via_imprint,
                )
            } else {
                via_imprint
            }
        } else {
            found
        };
        // A state recalled under min_gap before the rewind is the rewind
        // state: no second copy (keptNear's rule).
        if let Some(x) = e
            && Some(x) != found
        {
            let xat = self.entry(x).at;
            if xat <= self.active_rewind_at
                && self.active_rewind_at - xat < self.rules.min_gap
            {
                self.entry_mut(x).rewind = true;
                self.active_rewind_at = xat;
                let end = (xat as usize) + (self.rules.lookahead as usize);
                self.active_rewind_key = if end <= prompt.len() {
                    Self::shared_key(&prompt[..end])
                } else {
                    0
                };
            }
        }
        // The ring records the key the store holds, once, after the adoption.
        self.note_rewind();
        crate::prompt_cache_divergence::report_store(
            self,
            prompt,
            spans,
            e.map(|id| self.entry(id)),
        );
        if e.is_none() {
            self.counts.misses += 1;
        }
        // The lookup's miss reason, read-only, after the store chose the
        // entry (upstream lookupUserAt's `miss.derive`).
        let miss = self.derive_miss_ids(
            prompt,
            starts,
            spans,
            e,
            self.image_query.as_deref().unwrap_or(&[]),
            self.image_frame,
        );
        if miss.reason != crate::prompt_cache_miss::Reason::None {
            self.miss_counts[miss.reason.index()] += 1;
        }
        // Why the lookup resumed no deeper, read before marks or reserve
        // change the store (upstream lookupUserAt's `why.diagnose`).
        let why = crate::prompt_cache_why::diagnose(
            self,
            prompt,
            starts,
            spans,
            e.map(|id| self.entry(id)),
        );
        let from = e.map(|id| self.entry(id).at).unwrap_or(0);
        let previous: Vec<u32> = match e {
            Some(id) => self.entry(id).last.clone(),
            None if self.rules.fork => {
                let refs: Vec<&Entry> = self.entries.iter().collect();
                tensorfold_core::prompt_cache_fork::longest_shared(&refs, prompt, self.salt).to_vec()
            }
            None => Vec::new(),
        };
        let ordinary = if self.active_rewind_at == 0 {
            let raw = self.marks(prompt, from, history_len, shared, starts, &previous);
            self.fitting(raw)
        } else {
            let raw = self.marks_rewind(
                prompt,
                from,
                history_len,
                self.active_rewind_at,
                shared,
                starts,
                &previous,
            );
            let fitted = self.fitting(raw);
            self.fitting_rewind(fitted, endpoint, self.active_rewind_at, endpoint_bytes)
        };
        let known_end = if user_end <= history_len { user_end } else { 0 };
        let marks_ = crate::prompt_interior::add(
            self,
            prompt,
            from,
            known_end,
            rewind_len,
            starts,
            spans,
            ordinary,
            endpoint,
            endpoint_bytes,
            e,
        );
        let laddered = crate::prompt_intermediate::add(
            self,
            prompt,
            from,
            history_len,
            starts,
            spans,
            marks_,
            endpoint,
            endpoint_bytes,
            e,
        );
        let marked = crate::prompt_message_starts::add(
            self,
            prompt,
            born,
            from,
            history_len,
            starts,
            spans,
            laddered,
            endpoint,
            endpoint_bytes,
            e,
        );
        // The shared cuts this pass keeps, and a short prompt's mark inside a
        // shared block: other conversations resume them.
        for &w in shared {
            let at = if self.rules.planned {
                self.start_at(starts, w)
            } else {
                w
            };
            for &m in &marked {
                if m == at
                    || (m < at
                        && !self.rules.planned
                        && prompt.len() < self.rules.min_prompt as usize)
                {
                    let n = (m + self.rules.lookahead) as usize;
                    self.note_shared(&prompt[..n]);
                }
            }
        }
        // The primary endpoint follows the warm/lookahead and planned cuts
        // (upstream lookupUserAt's `endpointFor`); with no history the
        // deepest planned mark stands in.
        let mut primary =
            crate::prompt_cache_reserve::endpoint_for(self, prompt, from, history_len, starts, spans);
        if history_len == 0 && primary == 0 {
            for &at in &marked {
                if at != self.active_rewind_at {
                    primary = primary.max(at);
                }
            }
        }
        self.reserve(prompt, born, e, &marked, spans, primary);
        let marks_ = crate::prompt_cache_reserve::fitting(
            self,
            prompt,
            marked,
            spans,
            e,
            born,
            primary,
        );
        if let Some(id) = e {
            self.entry_mut(id).borrowers += 1; // an outstanding lookup, released by resumed or release
        }
        Lookup {
            entry: e,
            marks: marks_,
            miss: Some(miss),
            why,
        }
    }

    /// `lookup` under an image query and frame: the query is scoped around
    /// the lookup and the store's frame reset (upstream `cache_images.zig:43
    /// lookupUserFrame`). The port owns the query identities rather than
    /// borrowing the request's image slice.
    #[allow(clippy::too_many_arguments)] // upstream's own signature
    pub fn lookup_user_frame(
        &mut self,
        prompt: &[u32],
        born: u32,
        history_len: u32,
        rewind_len: u32,
        user_end: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
        frame: u32,
    ) -> Lookup {
        let prev_frame = self.image_frame;
        let prev_query = self.image_query.take();
        self.image_frame = frame;
        self.image_query = Some(crate::cache_images::identities(images));
        let l = self.lookup_user_at(
            prompt, born, history_len, rewind_len, user_end, shared, starts, spans, true,
        );
        self.image_frame = prev_frame;
        self.image_query = prev_query;
        l
    }

    /// `lookup_user_frame` under frame 0 (upstream `cache_images.zig:37
    /// lookupUser`).
    #[allow(clippy::too_many_arguments)] // upstream's own signature
    pub fn lookup_user_images(
        &mut self,
        prompt: &[u32],
        born: u32,
        history_len: u32,
        rewind_len: u32,
        user_end: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
    ) -> Lookup {
        self.lookup_user_frame(
            prompt, born, history_len, rewind_len, user_end, shared, starts, spans, images, 0,
        )
    }

    /// One entry by its id, to change.
    fn entry_mut(&mut self, id: u64) -> &mut Entry {
        self.entries
            .iter_mut()
            .find(|e| e.id == id)
            .expect("the looked-up entry")
    }

    /// A lookup's entry let go without a resume (the caller declined it).
    ///
    /// Upstream: `prompt_cache.zig:232  release`.
    /// The live entry `serial` names, borrowed again (None when evicted or
    /// expired, or for 0). Upstream: `prompt_cache.zig:221  pub fn reborrow`.
    pub fn reborrow(&mut self, serial: u64) -> Option<u64> {
        if serial == 0 {
            return None;
        }
        for e in &mut self.entries {
            if e.serial == serial && !e.expired {
                e.borrowers += 1;
                return Some(e.id);
            }
        }
        None
    }

    pub fn release(&mut self, id: u64) {
        let e = self.entry_mut(id);
        e.borrowers = e.borrowers.saturating_sub(1);
        self.collect_expired();
    }

    /// Whether an outstanding lookup still borrows `saved`'s state: the
    /// family spares it while restoring. Expired states are never borrowed.
    /// Upstream: `prompt_cache.zig:231  pub fn borrowed`.
    pub fn borrowed(&self, saved: &Saved) -> bool {
        self.borrowed_ptr(F::saved_ptr(saved) as usize)
    }

    /// `borrowed` keyed by the state's opaque pointer value, for a caller
    /// that cannot hold an `&Saved` borrow of its own entry.
    pub fn borrowed_ptr(&self, target: usize) -> bool {
        self.entries.iter().any(|e| {
            !e.expired
                && e.borrowers > 0
                && F::saved_ptr(&e.saved) as usize == target
        })
    }

    /// `borrowed` keyed by the entry's id (the port's lookup handle).
    pub fn borrowed_id(&self, id: u64) -> bool {
        self.entries
            .iter()
            .any(|e| e.id == id && !e.expired && e.borrowers > 0)
    }

    /// A backend operation invalidated the state `saved` names (immediate,
    /// no destruction or allocation): an outstanding lookup keeps the entry
    /// alive until it releases. Upstream: `prompt_cache_lifetime.zig:5
    /// expired`.
    pub fn expired(&mut self, saved: &Saved) {
        let target = F::saved_ptr(saved) as usize;
        self.expired_ptr(target);
    }

    /// `expired` keyed by the state's opaque pointer value, for a caller
    /// that cannot hold an `&Saved` borrow of its own entry.
    pub fn expired_ptr(&mut self, target: usize) {
        let found = self.entries.iter().position(|e| {
            !e.expired && F::saved_ptr(&e.saved) as usize == target
        });
        if let Some(i) = found {
            let e = &mut self.entries[i];
            e.expired = true;
            e.removed_as = crate::prompt_cache_miss::Reason::Expired;
            e.gone = crate::why::Reason::Expired;
            self.counts.evicted += 1;
        }
    }

    /// Reclaim expired entries between backend operations, keeping every
    /// outstanding lookup alive. Upstream: `prompt_cache_lifetime.zig:13
    /// collect`.
    pub fn collect_expired(&mut self) {
        let mut i = 0usize;
        while i < self.entries.len() {
            if self.entries[i].expired && self.entries[i].borrowers == 0 {
                self.remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Room for every state the pass keeps, made before it. Upstream:
    /// `reserve` (prompt_cache.zig:416, `prompt_cache_reserve.zig:97`).
    #[allow(clippy::too_many_arguments)]
    fn reserve(
        &mut self,
        prompt: &[u32],
        born: u32,
        from: Option<u64>,
        marks: &[u32],
        spans: &[Span],
        endpoint: u32,
    ) {
        crate::prompt_cache_reserve::reserve(self, prompt, born, from, marks, spans, endpoint);
    }

    /// Whether this lookup's rewind prefix came up recently, then remember it
    /// as the newest (a repeat moves up). Upstream:
    /// `prompt_cache.zig:419  noteRewind`.
    pub(crate) fn note_rewind(&mut self) {
        let key = self.active_rewind_key;
        self.active_rewind_repeat = false;
        if key == 0 {
            return;
        }
        let seen = self.recent_rewinds.iter().position(|&k| k == key);
        self.active_rewind_repeat = seen.is_some();
        if let Some(i) = seen {
            self.recent_rewinds[i] = 0;
        }
        self.recent_rewinds[self.recent_next as usize] = key;
        self.recent_next =
            ((self.recent_next as usize + 1) % self.recent_rewinds.len()) as u8;
    }

    /// Every kept state goes after a weight change. Upstream: `clear`.
    pub fn clear(&mut self) {
        if let Some(mut d) = self.disk.take() {
            crate::rows_write::stop(&mut d, crate::rows_io::now_ns());
        }
        for e in &mut self.entries {
            e.expired = true;
            e.removed_as = crate::prompt_cache_miss::Reason::Cleared;
            e.gone = crate::why::Reason::Cleared;
        }
        self.collect_expired();
        self.shared_keys.clear();
        self.imprint = None;
        self.active_rewind_at = 0;
        self.active_rewind_repeat = false;
        self.recent_rewinds = [0; 16];
        self.resume_carry = crate::prompt_cache_decay::Credit::default();
        self.request_gen = 0;
    }

    /// Forget a failed state matching the token prefix and canonical spans
    /// through at. Upstream: `forget`.
    pub fn forget(&mut self, prompt: &[u32], at: u32, spans: &[Span]) {
        for i in 0..self.entries.len() {
            let e = &self.entries[i];
            if !e.expired
                && e.salt == self.salt
                && e.at == at
                && e.tokens.len() <= prompt.len()
                && e.tokens[..] == prompt[..e.tokens.len()]
                && cache_modes::equal(&e.decode_spans, spans, at)
                && self.images_match(e)
            {
                self.counts.failed += 1;
                self.entries[i].expired = true;
                self.entries[i].gone = crate::why::Reason::Expired;
                // An outstanding lookup keeps the entry alive until it releases.
                self.collect_expired();
                return;
            }
        }
    }

    pub(crate) fn shared_key(tokens: &[u32]) -> u64 {
        // Upstream: Wyhash over the tokens' bytes (`Store.sharedKey`).
        let mut h = tensorfold_core::wyhash::Wyhash::init(0);
        for t in tokens {
            h.update(&t.to_le_bytes());
        }
        h.final_()
    }

    fn note_shared(&mut self, tokens: &[u32]) {
        let k = Self::shared_key(tokens);
        if self.shared_keys.contains(&k) {
            return;
        }
        if self.shared_keys.len() == SHARED_KEYS {
            self.shared_keys.remove(0);
        }
        self.shared_keys.push(k);
    }

    fn family_spare(&mut self) -> u64 {
        self.family.spare()
    }

    /// The marks whose state the budget can hold; the rest are refused now.
    /// Upstream: `fitting` (prompt_cache.zig:252).
    fn fitting(&mut self, marks: Vec<u32>) -> Vec<u32> {
        let mut out = Vec::new();
        for at in marks {
            if self.hold {
                break; // memory pressure: the pass keeps nothing new, so none is planned
            }
            let bytes = self.family.bytes(at);
            if bytes <= self.budget {
                out.push(at);
            } else {
                self.counts.refused += 1;
                note(format_args!(
                    "kept nothing at {at} tokens: {} MiB passes the {} MiB budget{}",
                    bytes >> 20,
                    self.budget >> 20,
                    self.over
                ));
            }
        }
        out
    }

    /// Fitted marks that the budget holds together: the history's first,
    /// then the rewind, then the rest in order. Upstream: `fittingRewind`.
    fn fitting_rewind(
        &mut self,
        marks: Vec<u32>,
        endpoint: u32,
        rewind: u32,
        endpoint_bytes: u64,
    ) -> Vec<u32> {
        let mut out = Vec::new();
        let mut used: u64 = 0;
        if endpoint_bytes <= self.budget && endpoint_bytes > 0 {
            used = endpoint_bytes;
            if marks.contains(&endpoint) {
                out.push(endpoint);
            }
        }
        if self.active_rewind_at == rewind && marks.contains(&rewind) {
            out.push(rewind);
        }
        if self.active_rewind_at == rewind {
            used += self.family.bytes(rewind);
        }
        for at in marks {
            if at == endpoint || at == rewind {
                continue;
            }
            let bytes = self.family.bytes(at);
            if bytes <= self.budget.saturating_sub(used) {
                out.push(at);
                used += bytes;
            }
        }
        out.sort_unstable();
        out
    }

    /// A looked-up entry's restore went through (it is now the prompt's),
    /// or failed (dropped: the pass ran from 0). Upstream: `resumed`.
    pub fn resumed(&mut self, id: u64, prompt: &[u32], ok: bool) {
        let failure = (!ok).then_some(StoreError::RestoreRejected);
        self.resumed_with_reason(id, prompt, failure);
    }

    /// `resumed` preserving the failure's reason, reporting whether the
    /// state was already expired on arrival before releasing its borrow.
    /// Upstream: `resumedWithReason` (prompt_cache_lifetime.zig:32).
    pub fn resumed_with_reason(
        &mut self,
        id: u64,
        prompt: &[u32],
        failure: Option<StoreError>,
    ) {
        let Some(i) = self.entries.iter().position(|e| e.id == id) else {
            return;
        };
        if let Some(err) = failure {
            let detail = RestoreDetails {
                kept: self.entries[i].at,
                prompt: prompt.len(),
                expired: self.entries[i].expired,
                err,
            };
            crate::prompt_cache_restore::report_sink(
                self.restore_log.as_deref_mut(),
                &detail,
            );
            self.counts.failed += 1;
            self.entries[i].expired = true;
            self.entries[i].removed_as = crate::prompt_cache_miss::Reason::RestoreFailed;
            self.entries[i].gone = crate::why::Reason::RestoreFailed;
            self.release(id);
            return;
        }
        self.clock += 1;
        self.entries[i].used = self.clock;
        self.entries[i].seen.hit(self.clock);
        crate::prompt_cache_decay::resumed(self, id);
        let branch = crate::prompt_cache_policy::continued_later(self, &self.entries[i])
            && prompt != self.entries[i].last.as_slice();
        self.entries[i].branched = self.entries[i].branched || branch;
        self.entries[i].last = prompt.to_vec();
        self.counts.hits += 1;
        self.release(id);
    }

    /// Where a pass from `from` keeps states: the history, then min_gap
    /// apart the stable prefix and shared blocks. Upstream: `marks`.
    fn marks(
        &self,
        prompt: &[u32],
        from: u32,
        history_len: u32,
        shared: &[u32],
        starts: &[u32],
        previous: &[u32],
    ) -> Vec<u32> {
        self.marks_rewind(prompt, from, history_len, 0, shared, starts, previous)
    }

    /// `marks` with the active rewind second: kept however near the other
    /// marks, never at or before the resume point. Upstream: `marksRewind`
    /// (prompt_cache.zig:327) — the argument count upstream's own.
    #[allow(clippy::too_many_arguments)]
    fn marks_rewind(
        &self,
        prompt: &[u32],
        from: u32,
        history_len: u32,
        rewind: u32,
        shared: &[u32],
        starts: &[u32],
        previous: &[u32],
    ) -> Vec<u32> {
        if prompt.len() < self.rules.min_prompt as usize {
            return Vec::new();
        }
        let mut out: Vec<u32> = Vec::new();
        let mut want: Vec<u32> = Vec::new();
        // A warm pass (its history the whole prompt) keeps where a state can
        // be keyed, its lookahead before the end
        // (prompt_cache.zig:493-496).
        let warm_pass = self.rules.warm != Warm::Off
            && history_len as usize == prompt.len()
            && self.rules.lookahead > 0;
        let repeat_at = self.repeat_log.mark(
            self.rules.repeat_min,
            prompt,
            from,
            self.rules.lookahead,
            self.rules.planned,
        );
        let history: u32 = if warm_pass {
            (prompt.len() - self.rules.lookahead as usize) as u32
        } else if history_len == 0 {
            repeat_at
        } else {
            history_len
        };
        want.push(history);
        if rewind > 0 && self.active_rewind_at == rewind {
            want.push(rewind);
        }
        // the prompt this one parts from: the one it resumed, or (fork rule)
        // on a miss the kept one sharing the most (prompt_cache.zig:499-500)
        let kept: Vec<u32> = if previous.is_empty() && self.rules.fork {
            let refs: Vec<&Entry> = self.entries.iter().collect();
            tensorfold_core::prompt_cache_fork::longest_shared(&refs, prompt, self.salt).to_vec()
        } else {
            previous.to_vec()
        };
        let part: u32 = if kept.is_empty() {
            0
        } else {
            kept.iter()
                .zip(prompt)
                .position(|(a, b)| a != b)
                .unwrap_or(kept.len().min(prompt.len())) as u32
        };
        // the fork rule keeps one before the part, however near: a state at
        // `at` is keyed with the token at `at` (prompt_cache.zig:503-504)
        let stable: u32 = if part == 0 || part >= history_len || part < history_len / 2 {
            0
        } else if self.rules.fork {
            part.saturating_sub(self.rules.lookahead)
        } else {
            part
        };
        if stable > 0 {
            want.push(stable);
        }
        want.extend_from_slice(shared);
        // tail: a prompt that names no history keeps its last chunk too
        // (prompt_cache.zig:506-507)
        if self.rules.tail && history_len == 0 {
            want.push(
                (prompt.len() as u32)
                    .saturating_sub(self.rules.lookahead.max(1)),
            );
        }
        let fork_at = if self.rules.fork && self.rules.planned {
            self.start_at(starts, stable)
        } else {
            stable
        };
        for (k, &w) in want.iter().enumerate() {
            let at = if self.rules.planned {
                self.start_at(starts, w)
            } else {
                w
            };
            if at <= from
                || at + self.rules.lookahead > prompt.len() as u32
                || at >= prompt.len() as u32
                || !self.usable(at, starts)
            {
                continue;
            }
            let priority =
                (rewind > 0 && k == 1 && at == rewind) || (self.rules.fork && at == fork_at);
            if !priority
                && !(k == 0 && warm_pass)
                && at.saturating_sub(from) < self.rules.min_gap
                && (k > 0 || (from > 0 && self.rules.warm == Warm::On))
            {
                continue;
            }
            if k > 0 && !priority {
                // The history's mark always (warm families: away from the
                // resume point); the others away from it and each other
                if out
                    .iter()
                    .any(|&o| o.max(at).saturating_sub(o.min(at)) < self.rules.min_gap)
                {
                    continue;
                }
            }
            if !out.contains(&at) {
                out.push(at);
            }
        }
        out.sort_unstable();
        out
    }

    /// A learned state on disk longer than `have`, read back as a shared
    /// entry; else `have` (none, or reading failed). Upstream: `recall`
    /// (prompt_cache.zig:427).
    fn recall_imprint(
        &mut self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
        have: Option<u64>,
    ) -> Option<u64> {
        if self.imprint.is_none() || !self.family.reads_learned() {
            return have;
        }
        let have_at = have
            .and_then(|id| self.entries.iter().find(|e| e.id == id))
            .map(|e| e.at)
            .unwrap_or(0);
        let best = {
            let im = self.imprint.as_ref().unwrap();
            im.best(prompt, starts, self.rules.planned, have_at)
        };
        let Some(m) = best else {
            return have;
        };
        let (key, at, state_bytes) = (m.key, m.at, m.bytes);
        let tokens = m.tokens.clone();
        // Image requests, reserved image words and requests with their own
        // images cannot resume a text-only learned state.
        if self.image_frame != 0
            || !crate::cache_images::disk_safe(&tokens)
            || !crate::cache_images::equal_ids(
                &[],
                self.image_query.as_deref().unwrap_or(&[]),
                tokens.len() as u32,
            )
        {
            return have;
        }
        // The request decodes rows the learned prompt pass prefilled: a
        // span-carrying request cannot resume it
        if !cache_modes::equal(&[], spans, at) {
            return have;
        }
        while state_bytes <= self.budget
            && (self.held.saturating_add(self.family_spare()).saturating_add(state_bytes)
                > self.budget
                || self.entries.len() >= self.most)
        {
            let Some(i) = crate::prompt_cache_others::victim(
                self,
                have,
                prompt,
                prompt.len() as u32,
                state_bytes,
                1,
            ) else {
                return have;
            };
            self.remove(i);
            self.counts.evicted += 1;
        }
        if state_bytes > self.budget {
            return have;
        }
        let dir = self.imprint.as_ref().unwrap().dir.clone();
        let saved = match self.family.read(&dir, key, at) {
            Some(Ok(s)) => s,
            _ => {
                note(format_args!(
                    "reading the learned {} tokens failed; forgotten, a later pass learns them again",
                    at
                ));
                self.unlearn(key);
                return have;
            }
        };
        self.imprint.as_mut().unwrap().touch(key);
        self.next_id += 1;
        let id = self.next_id;
        self.entries.push(Entry {
            id,
            serial: 0,
            tokens,
            salt: None,
            decode_spans: Vec::new(),
            at,
            saved,
            bytes: state_bytes,
            born: prompt.len() as u32,
            used: self.clock,
            resume_credit: 0,
            last: prompt.to_vec(),
            shared: true,
            seen: Seen::now(),
            branched: false,
            rewind: false,
            intermediate: false,
            ext: Vec::new(),
            borrowers: 0,
            images: Vec::new(),
            image_frame: 0,
            image_noted: false,
            expired: false,
            removed_as: crate::prompt_cache_miss::Reason::Evicted,
            gone: crate::why::Reason::Evicted,
        });
        self.held += state_bytes;
        self.index_add(id);
        crate::prompt_cache_policy::link(self, id);
        note(format_args!("read {} learned tokens from disk", at));
        Some(id)
    }

    /// Keep the state at `at` with its span prefix, evicting within the
    /// budget; `starts` are a learned cut's chunks (its disk write's).
    /// Upstream: `keep` (prompt_cache.zig:352).
    pub fn keep(
        &mut self,
        prompt: &[u32],
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
    ) -> bool {
        self.keep_born_frame(
            prompt,
            prompt.len() as u32,
            at,
            owner,
            starts,
            spans,
            &[],
            0,
        )
    }

    /// `keep` as a prompt of `born` tokens. Upstream: `keepBorn`
    /// (`prompt_cache.zig:350`).
    pub fn keep_born(
        &mut self,
        prompt: &[u32],
        born: u32,
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
    ) -> bool {
        self.keep_born_frame(prompt, born, at, owner, starts, spans, &[], 0)
    }

    /// `keep_born` under an image query and frame: the exact image prefix
    /// identifies the state beside the prompt, and image states stay in RAM.
    /// Upstream: `cache_images.zig:60  keepBornFrame`.
    #[allow(clippy::too_many_arguments)] // upstream's own signature
    pub fn keep_born_frame(
        &mut self,
        prompt: &[u32],
        born: u32,
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
        frame: u32,
    ) -> bool {
        let prev_frame = self.image_frame;
        let prev_query = self.image_query.take();
        self.image_frame = frame;
        self.image_query = Some(crate::cache_images::identities(images));
        let kept = self.place_born_frame(prompt, born, at, owner, starts, spans, images, frame);
        if !kept {
            // A later prompt on this path says not_kept, not cold.
            crate::prompt_cache_why::refused(self, prompt, at, spans);
        }
        self.image_frame = prev_frame;
        self.image_query = prev_query;
        kept
    }

    /// `keep_born` under an image query and frame with no frame (upstream
    /// `cache_images.keepBorn`).
    #[allow(clippy::too_many_arguments)] // upstream's own signature
    pub fn keep_born_images(
        &mut self,
        prompt: &[u32],
        born: u32,
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
    ) -> bool {
        self.keep_born_frame(prompt, born, at, owner, starts, spans, images, 0)
    }

    #[allow(clippy::too_many_arguments)] // upstream's own signature
    fn place_born_frame(
        &mut self,
        prompt: &[u32],
        born: u32,
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
        frame: u32,
    ) -> bool {
        self.collect_expired();
        let n = at as usize + self.rules.lookahead as usize;
        if at == 0 || n > prompt.len() || self.hold {
            return false;
        }
        self.clock += 1;
        let shared = self
            .shared_keys
            .contains(&Self::shared_key(&prompt[..n]));
        let same = self.entries.iter().position(|e| {
            !e.expired
                && e.salt == self.salt
                && e.at == at
                && e.tokens[..] == prompt[..n]
                && cache_modes::equal(&e.decode_spans, spans, at)
                && crate::cache_images::matches(e, images, frame)
        });
        let active_rewind_at = self.active_rewind_at;
        let active_rewind_key = self.active_rewind_key;
        if let Some(i) = same {
            {
                let e = &mut self.entries[i];
                e.used = self.clock; // the same state again: no copy
                e.seen.touch(self.clock);
                e.shared = e.shared || shared;
                e.rewind = e.rewind
                    || (at == active_rewind_at
                        && Self::shared_key(&e.tokens) == active_rewind_key);
            }
            let id = self.entries[i].id;
            crate::prompt_cache_decay::kept(self, id, prompt);
            if shared {
                self.learn(id, starts);
            }
            let generation = if self.request_gen != 0 {
                self.request_gen
            } else {
                self.next_request += 1;
                self.next_request
            };
            let Store { disk, family, entries, .. } = self;
            if let Some(r) = disk.as_mut()
                && r.second_sight.enabled_now()
            {
                let _ = crate::rows_write::queued_gen(r, family, entries, i, starts, generation);
            }
            return true;
        }
        let image_noted = self.disk.is_some()
            && crate::rows_write::image_noted(self, &prompt[..n], images, frame);
        let image_ids = crate::cache_images::prefix(images, n as u32);
        let decoded = cache_modes::prefix(spans, at);
        let bytes = self.family.bytes(at);
        if bytes > self.budget || self.most == 0 {
            self.counts.refused += 1;
            self.ring.note(&prompt[..n], at, crate::prompt_cache_miss::Reason::NotKept);
            note(format_args!(
                "kept nothing at {at} tokens: {} MiB passes the {} MiB budget{}",
                bytes >> 20,
                self.budget >> 20,
                self.over
            ));
            return false;
        }
        let promised = self
            .reservation_guard
            .as_ref()
            .map(|g| g.promised)
            .unwrap_or_default();
        let limit = self.budget.saturating_sub(promised.bytes);
        let slots = self.most.saturating_sub(promised.slots);
        if self.reservation_guard.is_some() {
            let can = crate::prompt_cache_reserve::evictable(self, None, prompt);
            // Only a charged-state family can use reusable storage for less
            // than its conservative byte estimate.
            let reuse = promised.bytes == 0
                && self.family.has_reuses()
                && self.family.has_charged();
            if bytes > limit
                || slots == 0
                || (!reuse
                    && self.held.saturating_sub(can.bytes).saturating_add(bytes) > limit)
                || self.entries.len().saturating_sub(can.slots) >= slots
            {
                self.ring.note(&prompt[..n], at, crate::prompt_cache_miss::Reason::NotKept);
                return self.fail(at, StoreError::CachePromised);
            }
        }
        // Room: a slot and spare storage this save can take, else new
        // storage inside the unpromised budget (upstream prompt_cache_keep).
        while !self.entries.is_empty() {
            if self.family.reuses(at)
                && self.entries.len() < slots
                && (promised.bytes == 0 || self.held.saturating_add(bytes) <= limit)
            {
                break;
            }
            let free_ = self.family_spare();
            if self.held.saturating_add(free_).saturating_add(bytes) <= limit
                && self.entries.len() < slots
            {
                break;
            }
            if free_ > 0 {
                // Spare that cannot take this state goes before any state
                let room = limit.saturating_sub(self.held).saturating_sub(bytes);
                self.family.trim(room);
                if self.family_spare() < free_ {
                    continue;
                }
            }
            // Its storage may come back spare and take this state
            let Some(i) = crate::prompt_cache_others::victim(
                self, None, prompt, born, bytes, 1,
            ) else {
                self.ring.note(&prompt[..n], at, crate::prompt_cache_miss::Reason::NotKept);
                return if self.keep_others {
                    crate::prompt_cache_others::refuse(self, at, bytes)
                } else {
                    self.fail(at, StoreError::CacheBorrowed)
                };
            };
            self.remove(i);
            self.counts.evicted += 1;
        }
        if bytes > limit || slots == 0 {
            self.ring.note(&prompt[..n], at, crate::prompt_cache_miss::Reason::NotKept);
            return self.fail(at, StoreError::CachePromised);
        }
        if self.entries.is_empty() {
            let room = self.budget.saturating_sub(bytes);
            self.family.trim(room);
        }
        self.next_id += 1;
        let id = self.next_id;
        let saved = match self.family.save(owner, at) {
            Ok(s) => s,
            Err(err) => return self.fail(at, err),
        };
        let charged = self.family.charged(&saved, at);
        let rewind = at == self.active_rewind_at
            && Self::shared_key(&prompt[..n]) == self.active_rewind_key;
        let intermediate = is_intermediate(self.rules, prompt.len(), at);
        let entry = Entry {
            id,
            serial: 0,
            tokens: prompt[..n].to_vec(),
            salt: self.salt,
            decode_spans: decoded,
            at,
            saved,
            bytes: charged,
            born,
            used: self.clock,
            resume_credit: 0,
            last: prompt.to_vec(),
            shared,
            seen: Seen::now(),
            branched: false,
            rewind,
            intermediate,
            ext: Vec::new(),
            borrowers: 0,
            images: image_ids,
            image_frame: frame,
            image_noted,
            expired: false,
            removed_as: crate::prompt_cache_miss::Reason::Evicted,
            gone: crate::why::Reason::Evicted,
        };
        self.held += charged;
        self.counts.kept += 1;
        self.entries.push(entry);
        self.index_add(id);
        crate::prompt_cache_policy::link(self, id);
        crate::prompt_cache_decay::kept(self, id, prompt);
        if shared {
            self.learn(id, starts);
        }
        let generation = if self.request_gen != 0 {
            self.request_gen
        } else {
            self.next_request += 1;
            self.next_request
        };
        let idx = self.entries.len() - 1;
        {
            let Store { disk, family, entries, .. } = self;
            if let Some(r) = disk.as_mut() {
                let _ = crate::rows_write::queued_gen(r, family, entries, idx, starts, generation);
            }
        }
        // Spare storage only inside what the budget leaves
        let room = self.budget.saturating_sub(self.held);
        self.family.trim(room);
        true
    }

    fn fail(&mut self, at: u32, err: StoreError) -> bool {
        self.counts.failed += 1;
        note(format_args!(
            "keeping {at} tokens failed ({err}); a later turn prefills them"
        ));
        false
    }

    /// The entry to free first, never `skip`: a superseded one, oldest
    /// first; else the oldest, the turn's rewind last. Upstream:
    /// `victimBut` (prompt_cache_policy.zig:5).
    pub(crate) fn victim_but(
        &self,
        skip: Option<u64>,
        prompt: &[u32],
        born: u32,
    ) -> Option<usize> {
        crate::prompt_cache_policy::victim_but(self, skip, prompt, born)
    }

    /// Upstream: `prompt_cache.zig:585  victimMain`.
    pub fn victim_main(
        &self,
        skip: Option<u64>,
        prompt: &[u32],
        born: u32,
    ) -> Option<usize> {
        crate::prompt_cache_policy::victim_main(self, skip, prompt, born)
    }

    /// Every state except the newest `retain` complete states dropped; the
    /// plans reset. Returns the states dropped and the RAM bytes freed.
    ///
    /// Upstream: `rows_ask.zig:160  fn flush` (the entry-side half).
    pub(crate) fn flush_states_retain(&mut self, retain: usize) -> (usize, u64) {
        let n = self.entries.len();
        let bytes = self.held;
        let newer = |a: &Entry, b: &Entry| {
            a.used > b.used || (a.used == b.used && a.id > b.id)
        };
        let mut cutoff: Option<(u64, u64)> = None;
        for _ in 0..retain {
            let mut best: Option<&Entry> = None;
            for e in &self.entries {
                if e.expired
                    || cutoff.is_some_and(|(u, i)| {
                        !(u > e.used || (u == e.used && i > e.id))
                    })
                {
                    continue;
                }
                if best.is_none_or(|b| newer(e, b)) {
                    best = Some(e);
                }
            }
            match best {
                Some(e) => cutoff = Some((e.used, e.id)),
                None => break,
            }
        }
        for e in &mut self.entries {
            let drop = if retain == 0 {
                true
            } else {
                cutoff.is_some_and(|(u, i)| {
                    u > e.used || (u == e.used && i > e.id)
                })
            };
            if drop {
                e.expired = true;
            }
        }
        while let Some(i) = self.entries.iter().position(|e| e.expired) {
            self.remove(i);
        }
        let dropped = n - self.entries.len();
        let ram_freed = bytes.saturating_sub(self.held);
        self.shared_keys.clear();
        self.active_rewind_at = 0;
        (dropped, ram_freed)
    }

    /// Whether any rows write waits.
    pub fn rows_pending(&self) -> bool {
        self.disk
            .as_ref()
            .is_some_and(crate::rows_write::pending)
    }

    /// Whether a rows write step can make progress now.
    pub fn rows_ready(&self) -> bool {
        self.disk
            .as_ref()
            .is_some_and(crate::rows_write::ready)
    }

    /// Drains the rows writer until empty or `deadline` (monotonic ns); the
    /// states left unwritten.
    pub fn rows_drain(&mut self, deadline: i128) -> usize {
        let Store { disk, family, entries, .. } = self;
        if let Some(r) = disk.as_mut() {
            crate::rows_write::drain(r, family, entries, deadline)
        } else {
            0
        }
    }

    /// Stops the rows writer at `deadline`.
    pub fn rows_stop(&mut self, deadline: i128) {
        if let Some(r) = self.disk.as_mut() {
            crate::rows_write::stop(r, deadline);
        }
    }

    /// One rows write step over the store's disk and entries.
    pub fn rows_step(&mut self, budget_ns: i128) -> bool {
        let Store { disk, family, entries, .. } = self;
        if let Some(r) = disk.as_mut() {
            crate::rows_write::step_budget(r, family, entries, budget_ns)
        } else {
            false
        }
    }

    /// A prompt pass's tokens and time, for the store's choice between a disk
    /// read and prefilling (upstream `lane_host_rows.zig:118`).
    pub fn rows_prefilled(&mut self, tokens: usize, ns: i128) {
        if let Some(r) = self.disk.as_mut() {
            r.prefilled(tokens, ns);
        }
    }

    /// Whether the engine's idle turn owes an age-expiry sweep
    /// (`rows_expiry.zig:9 due`).
    pub fn rows_expiry_due(&self) -> bool {
        self.disk
            .as_ref()
            .is_some_and(crate::rows_expiry::due)
    }

    /// Forget this build's states older than `--spill-max-age`.
    pub fn rows_expire(&mut self, force: bool) {
        let Store { disk, family, .. } = self;
        if let Some(r) = disk.as_mut() {
            crate::rows_expiry::expire(r, family, force);
        }
    }

    /// Whether the disk writer is synchronous.
    pub fn rows_sync_writes(&self) -> bool {
        self.disk.as_ref().is_some_and(|r| r.sync_writes)
    }

    /// The planned stop's flush: scope stores return their budgets, a half-made
    /// learned cut settles, then the writer drains under `deadline`. Upstream
    /// `lane_host_rows.zig:110 flush`.
    pub fn rows_flush(&mut self, deadline: i128) -> usize {
        self.scopes_deinit();
        self.settle_imprint();
        self.rows_drain(deadline)
    }

    /// Every scope store's states dropped (a weight change; upstream
    /// `lane_host_learn.zig:57`).
    pub fn scopes_clear(&mut self) {
        for slot in &mut self.scoped.slots {
            slot.store.clear();
        }
    }

    /// Holds and sheds every scope store under memory pressure (upstream
    /// `lane_host_pressure.zig:21`).
    pub fn scopes_pressure(&mut self, hold: bool, mark: &dyn Fn(u64) -> u64) {
        for slot in &mut self.scoped.slots {
            slot.store.hold = hold;
            if hold {
                let target = mark(slot.store.budget);
                let _ = crate::prompt_cache_shed::shed(&mut slot.store, target);
            }
        }
    }

    /// Free every scope store, giving its budget and states back to this shared
    /// store (upstream `handover_stores.zig:75 deinit`).
    pub fn scopes_deinit(&mut self) {
        let mut scoped = std::mem::take(&mut self.scoped);
        scoped.deinit(Some(self));
        self.scoped = scoped;
    }

    /// How many live handover scope stores this host holds.
    pub fn scope_count(&self) -> usize {
        self.scoped.slots.iter().filter(|s| !s.dropped).count()
    }

    /// Whether live scope `scope` must fail rather than prefill; None when the
    /// scope has no live store.
    pub fn scope_gone(&self, scope: u64) -> Option<bool> {
        self.scoped.find(scope).map(|slot| slot.gone())
    }

    /// Whether the store has a rows disk tier (upstream `store.disk != null`).
    pub(crate) fn fetch_disk_present(&self) -> bool {
        self.disk.is_some()
    }

    /// Drops prefetched reads no queued request names (`lane_host_fetch.zig:30`
    /// `f.sweep(h, named)`).
    pub(crate) fn fetch_sweep_ops(&mut self, named: &dyn Fn(tensorfold_core::rows_chain::Name) -> bool) {
        if let Some(r) = self.disk.as_mut()
            && let Some(f) = r.fetch.as_ref()
        {
            f.sweep(named);
        }
    }

    /// The disk prefetcher, made with the environment's limits when missing
    /// (`lane_host_fetch.zig:35` `prefetch.ensure(r, h.io, wake)`).
    pub(crate) fn fetch_ensure_ops(
        &mut self,
        notify: crate::rows_prefetch::Notify,
    ) -> Option<Arc<crate::rows_prefetch::Prefetch>> {
        let r = self.disk.as_mut()?;
        crate::rows_prefetch::ensure(r, Some(notify))
    }

    /// Reaps completed writes (`lane_host_fetch.zig:38` `write.reap(r)`).
    pub(crate) fn fetch_reap_ops(&mut self) {
        let Store { disk, family, entries, .. } = self;
        if let Some(r) = disk.as_mut() {
            crate::rows_write::reap(r, family, entries);
        }
    }

    /// A staged save publishing this request's state (`lane_host_fetch.zig:48`
    /// `prefetch.writing(store, ...)`).
    pub(crate) fn fetch_writing_ops(
        &mut self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Option<tensorfold_core::rows_chain::Name> {
        crate::rows_prefetch::writing(self, prompt, starts, spans)
    }

    /// Starts reading the disk state a lookup would restore
    /// (`lane_host_fetch.zig:54` `f.start(r, prefetch.choose(store, ...) orelse continue)`).
    pub(crate) fn fetch_start_ops(
        &mut self,
        f: &crate::rows_prefetch::Prefetch,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Option<tensorfold_core::rows_chain::Name> {
        let i = crate::rows_prefetch::choose(self, prompt, starts, spans)?;
        let Store { disk, family, .. } = self;
        let r = disk.as_mut()?;
        f.start(r, family, i)
    }

    /// Whether a staged write in flight names `name` (`lane_host_fetch.zig:41`
    /// `w.names(name)`).
    pub(crate) fn fetch_worker_names_ops(&self, name: tensorfold_core::rows_chain::Name) -> bool {
        self.disk
            .as_ref()
            .and_then(|r| r.worker.as_ref())
            .is_some_and(|w| w.names(name))
    }

    /// The disk prefetcher, when one was made (`lane_host_fetch.zig:61`'s
    /// `r.fetch`).
    pub(crate) fn fetch_prefetch_ops(&self) -> Option<Arc<crate::rows_prefetch::Prefetch>> {
        self.disk.as_ref().and_then(|r| r.fetch.clone())
    }
}

/// Whether `at` belongs to the ladder: a power-of-two multiple of its
/// spacing, under the prompt's history. Upstream:
/// `prompt_intermediate.zig:9  pub fn is`.
pub(crate) fn is_intermediate(rules: Rules, prompt_len: usize, at: u32) -> bool {
    crate::prompt_intermediate::is(rules, prompt_len, at)
}

/// A line on the engine's log: unit tests hear it through the prompt-cache
/// note sink (as `prompt_cache_others.rs`), release builds log it.
fn note(args: std::fmt::Arguments<'_>) {
    #[cfg(test)]
    {
        tensorfold_core::prompt_cache_note::hear(args);
    }
    #[cfg(not(test))]
    {
        tensorfold_core::prompt_cache_note::note(args);
    }
}

/// The chunk start at or before `at` (0 when none). Upstream:
/// `floorStart` (prompt_cache.zig:522).
fn floor_start(starts: &[u32], at: u32) -> u32 {
    let mut best: u32 = 0;
    for &p in starts {
        if p <= at && p > best {
            best = p;
        }
    }
    best
}
/// A kept state's metadata for the host's queue snapshot (lane_cache_queue.zig:
/// `Entry` fields the snapshot reads), copied out of the store so the store
/// lock is not held while the snapshot guards.
#[derive(Clone, Debug)]
pub struct EntryMeta {
    pub id: u64,
    pub serial: u64,
    pub at: u32,
    pub expired: bool,
    pub tokens: Vec<u32>,
    pub salt: Option<u64>,
    pub decode_spans: Vec<Span>,
    pub images: Vec<crate::cache_images::Identity>,
    pub image_frame: u32,
    pub bytes: u64,
}

/// The store's engine-thread face, the type erasure the lane host holds
/// (upstream's `cache: ?*pc.Store`).
pub trait CacheStore: Send {
    /// The lookup without restoring (the pass restores itself); the caller
    /// later reports `resumed`.
    fn lookup_rewind(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        rewind_len: u32,
        shared: &[u32],
        starts: &[u32],
    ) -> Lookup;
    /// The lookup keyed with the host's decoded spans when it keeps them
    /// (`lane_host.zig:339`); the default passes no spans.
    fn lookup_rewind_spans(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        rewind_len: u32,
        shared: &[u32],
        starts: &[u32],
        _spans: &[Span],
    ) -> Lookup {
        self.lookup_rewind(prompt, history_len, rewind_len, shared, starts)
    }
    /// The user-aware lookup (`lookupUserFrame`): born, last-user end and
    /// message starts scoped around the lookup; the default keeps the older
    /// lookup seam.
    #[allow(clippy::too_many_arguments)]
    fn lookup_user_spans(
        &mut self,
        prompt: &[u32],
        _born: u32,
        history_len: u32,
        rewind_len: u32,
        _user_end: u32,
        _message_starts: &[u32],
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Lookup {
        self.lookup_rewind_spans(prompt, history_len, rewind_len, shared, starts, spans)
    }
    /// The pass standing at `at`: the state kept (upstream's kept hook).
    fn keep(
        &mut self,
        prompt: &[u32],
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
    ) -> bool;
    /// The keep keyed with the host's decoded spans when it keeps them.
    fn keep_spans(
        &mut self,
        prompt: &[u32],
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        _spans: &[Span],
    ) -> bool {
        self.keep(prompt, at, owner, starts)
    }
    /// A restored prefix's report: it went through, or its copy failed.
    fn resumed(&mut self, id: u64, prompt: &[u32], ok: bool);
    /// The report preserving the backend's refusal reason
    /// (`prompt_cache_lifetime.zig:32  resumedWithReason`).
    fn resumed_with_reason(
        &mut self,
        id: u64,
        prompt: &[u32],
        failure: Option<StoreError>,
    ) {
        self.resumed(id, prompt, failure.is_none());
    }
    /// Release a lookup without reporting a restore (a pass that did not
    /// restore the marked state); no eviction of the state's borrow.
    fn release_entry(&mut self, _id: u64) {}
    /// The live entry `serial` names, borrowed again (None when evicted or
    /// expired, or for 0). Upstream: `prompt_cache.zig:221  pub fn reborrow`.
    fn reborrow(&mut self, _serial: u64) -> Option<u64> {
        None
    }
    /// The saved state's pointer, for the Reuse the backend restores.
    fn saved_ptr(&mut self, id: u64) -> *mut core::ffi::c_void;
    /// The state's position: where the pass restores.
    fn entry_at(&self, id: u64) -> u32;
    /// Every kept state goes (a weight change).
    fn clear(&mut self);
    /// The kept count, for the report line.
    fn counts_kept(&self) -> u64;
    /// Memory pressure holds the store: no lookup marks, no new kept states
    /// (upstream `lane_host_pressure.zig:18  s.hold`).
    fn set_hold(&mut self, _hold: bool) {}
    /// Sheds kept states toward `mark`, least valuable first (upstream
    /// `prompt_cache_shed.shed` through `lane_host_pressure.zig:19`).
    fn shed(&mut self, _mark: u64) -> bool {
        false
    }
    /// The store's budget in bytes, for the pressure watermark.
    fn budget_bytes(&self) -> u64 {
        0
    }
    /// One per-request prompt-cache report line (`prompt_cache.zig:575
    /// pub const report = prompt_cache_report.report`).
    fn report(&mut self, _prompt: usize, _from: u32, _kept: u64, _now: i128) {}
    /// The kept prefix the prefix wait's lookup would resume, under `salt`
    /// (`lane_host_prefix.zig:48  store.find`): its position, 0 when none.
    fn prefix_find_at(
        &mut self,
        _salt: Option<u64>,
        _key: &[u32],
        _starts: &[u32],
        _spans: &[Span],
    ) -> u32 {
        0
    }
    /// The store's minimum spacing between cut marks
    /// (`lane_host_prefix.zig:49  store.rules.min_gap`).
    fn prefix_min_gap(&self) -> u32 {
        0
    }
    /// The store's state cap (`lane_host_prefix.zig:54  store.most`).
    fn prefix_most(&self) -> usize {
        0
    }
    /// Whether filling at `at` would serve this prompt
    /// (`lane_host_prefix.zig:60  store.wouldServe`).
    fn prefix_would_serve(
        &self,
        _prompt: &[u32],
        _starts: &[u32],
        _spans: &[Span],
        _kept: &[u32],
        _kept_spans: &[Span],
        _at: u32,
    ) -> bool {
        false
    }
    /// The family's `lookahead` rule (warm pass keepsEnd, lane_host_warm.zig:38).
    fn rule_lookahead(&self) -> u32 {
        0
    }
    /// Whether a warm pass keeps its end only where a state resumes
    /// (`rules.warm_usable`, lane_host_warm.zig:39).
    fn rule_warm_usable(&self) -> bool {
        false
    }
    /// Whether a state at `at` may be kept/resumed (`Store.usable`).
    fn usable_at(&self, _at: u32, _starts: &[u32]) -> bool {
        true
    }
    /// A lookup keyed with born/user-end/images and frame
    /// (upstream `lookupUserFrame`, prompt_cache.zig:369 via lane_cache_queue).
    #[allow(clippy::too_many_arguments)]
    fn lookup_user_frame(
        &mut self,
        prompt: &[u32],
        _born: u32,
        history_len: u32,
        rewind_len: u32,
        _user_end: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
        _images: &[crate::stream::Image<'_>],
        _frame: u32,
    ) -> Lookup {
        self.lookup_rewind_spans(prompt, history_len, rewind_len, shared, starts, spans)
    }
    /// A keep as a prompt of `born` tokens under image identities and frame
    /// (upstream `keepBornFrame`, cache_images.zig:60).
    #[allow(clippy::too_many_arguments)]
    fn keep_born_frame(
        &mut self,
        prompt: &[u32],
        _born: u32,
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
        _images: &[crate::stream::Image<'_>],
        _frame: u32,
    ) -> bool {
        self.keep_spans(prompt, at, owner, starts, spans)
    }
    /// A warm pass's endpoint keep: sets the request salt, mints the job's
    /// request generation once, and scopes both around `keep_born_frame`
    /// (lane_host_warm.zig:18-30).
    #[allow(clippy::too_many_arguments)]
    fn warm_keep_end(
        &mut self,
        prompt: &[u32],
        born: u32,
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
        frame: u32,
        _salt: Option<u64>,
        _continuation: bool,
        request_gen: &mut u64,
    ) -> bool {
        if *request_gen == 0 {
            *request_gen = 1;
        }
        self.keep_born_frame(prompt, born, at, owner, starts, spans, images, frame)
    }
    /// The store's salt for the current lookup/keep scope, and request
    /// generation (the lane-cache-queue scope's entry points).
    fn set_lookup_scope(&mut self, _salt: Option<u64>, _message_starts: &[u32]) {}
    fn entry_meta(&self, _id: u64) -> Option<EntryMeta> {
        None
    }
    fn entry_meta_by_serial(&self, _serial: u64) -> Option<EntryMeta> {
        None
    }
    fn entries_meta(&self) -> Vec<EntryMeta> {
        Vec::new()
    }
    fn set_reservation_guard(&mut self, _guard: Option<crate::prompt_cache_reserve::Guard>) {}
    fn set_keep_others(&mut self, _on: bool) {}
    /// Raw kept-entry count and budget for lane_cache_queue's snapshot.
    fn held_bytes(&self) -> u64 {
        0
    }
    fn budget_total(&self) -> u64 {
        0
    }
    fn most_entries(&self) -> usize {
        usize::MAX
    }
    fn entry_count(&self) -> usize {
        0
    }
    fn bump_failed(&mut self) {}
    /// The family's new bytes for a state at `at`.
    fn family_bytes(&self, _at: u32) -> u64 {
        0
    }
    /// Whether the family supplies a `trim` hook.
    fn family_has_trim(&self) -> bool {
        false
    }
    /// The family's free spare storage.
    fn spare_bytes(&mut self) -> u64 {
        0
    }
    /// Bytes/slots evictable under the current guard.
    fn evictable_room(
        &mut self,
        _skip: Option<u64>,
        _prompt: &[u32],
    ) -> crate::prompt_cache_reserve::Room {
        crate::prompt_cache_reserve::Room::default()
    }
    /// Whether a keep may evict states of other conversations.
    fn keep_others_on(&self) -> bool {
        false
    }
    /// The store's current lookup salt scope.
    fn salt_scope(&self) -> Option<u64> {
        None
    }
    fn set_salt_scope(&mut self, _salt: Option<u64>) {}
    fn message_starts_scope(&self) -> Vec<u32> {
        Vec::new()
    }
    fn set_message_starts_scope(&mut self, _starts: &[u32]) {}
    fn request_generation(&self) -> u64 {
        0
    }
    fn set_request_generation(&mut self, _generation: u64) {}
    /// Mint the next request generation, with the continuation bit when asked
    /// (upstream `Store.next_request` + `continuation_bit`).
    fn mint_request_gen(&mut self, _continuation: bool) -> u64 {
        1
    }
    fn take_reservation_guard(&mut self) -> Option<crate::prompt_cache_reserve::Guard> {
        None
    }
    /// Whether the store has a rows disk tier (`lane_host_fetch.zig:29`).
    fn fetch_disk_present(&self) -> bool {
        false
    }
    /// Drops prefetched reads no queued request names (`lane_host_fetch.zig:30`).
    fn fetch_sweep(&mut self, _named: &dyn Fn(tensorfold_core::rows_chain::Name) -> bool) {}
    /// The disk prefetcher with its wake callback (`lane_host_fetch.zig:35`).
    fn fetch_ensure(
        &mut self,
        _notify: crate::rows_prefetch::Notify,
    ) -> Option<Arc<crate::rows_prefetch::Prefetch>> {
        None
    }
    /// Reaps completed writes (`lane_host_fetch.zig:38`).
    fn fetch_reap(&mut self) {}
    /// A staged save publishing this request's state (`lane_host_fetch.zig:48`).
    fn fetch_writing(
        &mut self,
        _prompt: &[u32],
        _starts: &[u32],
        _spans: &[Span],
    ) -> Option<tensorfold_core::rows_chain::Name> {
        None
    }
    /// Starts reading the state a lookup would restore (`lane_host_fetch.zig:54`).
    fn fetch_start(
        &mut self,
        _f: &crate::rows_prefetch::Prefetch,
        _prompt: &[u32],
        _starts: &[u32],
        _spans: &[Span],
    ) -> Option<tensorfold_core::rows_chain::Name> {
        None
    }
    /// Whether a staged write in flight names `name` (`lane_host_fetch.zig:41`).
    fn fetch_worker_names(&self, _name: tensorfold_core::rows_chain::Name) -> bool {
        false
    }
    /// The disk prefetcher, when one was made (`lane_host_fetch.zig:61`).
    fn fetch_prefetch(&self) -> Option<Arc<crate::rows_prefetch::Prefetch>> {
        None
    }
    /// One rows write step (`lane_host_rows.answer`, `lane_host_rows.idle`).
    fn rows_step(&mut self, _budget_ns: i128) -> bool {
        false
    }
    /// Drains the rows writer on close (`lane_host_rows.flush`).
    fn rows_drain(&mut self, _deadline: i128) -> usize {
        0
    }
    /// A prompt pass's tokens and time (`lane_host_rows.prefilled`).
    fn rows_prefilled(&mut self, _tokens: usize, _ns: i128) {}
    /// Whether the idle turn owes an age-expiry sweep (`rows_expiry.due`).
    fn rows_expiry_due(&self) -> bool {
        false
    }
    /// Runs the age-expiry sweep (`rows_expiry.expire`).
    fn rows_expire(&mut self, _force: bool) {}
    /// Whether the disk writer is ready now (`rows_write.ready`).
    fn rows_ready(&self) -> bool {
        false
    }
    /// Whether the disk writer is synchronous.
    fn rows_sync_writes(&self) -> bool {
        false
    }
    /// The planned stop's flush: scope cleanup, learned settle, writer drain
    /// (`lane_host_rows.flush`).
    fn rows_flush(&mut self, deadline: i128) -> usize {
        self.rows_drain(deadline)
    }
    /// Answers one imprint ask from the store, or from the host's scope stores
    /// (`lane_host_rows.answer` / `handover_engine.answer`).
    fn imprint_answer(
        &mut self,
        ask: &mut crate::rows_ask::Ask,
        _keys: crate::rows_ask::Keys,
        _decoded_rows: bool,
    ) {
        if ask.op.handover() {
            ask.finish_handover(Err("HandoverUnsupported".to_string()));
        } else {
            ask.answer_none();
        }
    }
    /// Every scope store's states dropped (a weight change).
    fn scopes_clear(&mut self) {}
    /// Holds and sheds each scope store under memory pressure
    /// (`lane_host_pressure.zig:21`).
    fn scopes_pressure(&mut self, _hold: bool, _mark: &dyn Fn(u64) -> u64) {}
    /// Frees every scope store at the engine's flush/stop.
    fn scopes_deinit(&mut self) {}
    /// How many live handover scope stores are held.
    fn scope_count(&self) -> usize {
        0
    }
    /// Notes a served prompt in the repeat log (`prompt_cache_repeat.zig`).
    fn repeat_note(&mut self, _tokens: &[u32]) {}
    /// Whether keyed/image prompts count as repeats
    /// (`Rules.repeat_keyed`).
    fn repeat_keyed(&self) -> bool {
        false
    }
    /// #2349: the live scope store index for `scope`, if any.
    fn scoped_slot(&self, _scope: u64) -> Option<usize> {
        None
    }
    fn scoped_dropped(&self, _idx: usize) -> bool {
        true
    }
    fn scoped_gone(&self, _idx: usize) -> bool {
        true
    }
    fn scoped_acquire(&mut self, _idx: usize) {}
    fn scoped_release(&mut self, _idx: usize) {}
    #[allow(clippy::too_many_arguments)]
    fn scoped_lookup(
        &mut self,
        _idx: usize,
        _prompt: &[u32],
        _born: u32,
        _history_len: u32,
        _rewind_len: u32,
        _user_end: u32,
        _message_starts: &[u32],
        _shared: &[u32],
        _starts: &[u32],
        _spans: &[Span],
        _images: &[crate::stream::Image<'_>],
        _frame: u32,
    ) -> Lookup {
        Lookup::default()
    }
    fn scoped_saved_ptr(&mut self, _idx: usize, _id: u64) -> *mut core::ffi::c_void {
        std::ptr::null_mut()
    }
    fn scoped_entry_at(&self, _idx: usize, _id: u64) -> u32 {
        0
    }
    fn scoped_counts_kept(&self, _idx: usize) -> u64 {
        0
    }
    fn scoped_resumed(&mut self, _idx: usize, _id: u64, _prompt: &[u32], _ok: bool) {}
    fn scoped_resumed_with_reason(
        &mut self,
        idx: usize,
        id: u64,
        prompt: &[u32],
        failure: Option<StoreError>,
    ) {
        self.scoped_resumed(idx, id, prompt, failure.is_none());
    }
    fn scoped_release_entry(&mut self, _idx: usize, _id: u64) {}
    #[allow(clippy::too_many_arguments)]
    fn scoped_keep_born_frame(
        &mut self,
        _idx: usize,
        _prompt: &[u32],
        _born: u32,
        _at: u32,
        _owner: *mut core::ffi::c_void,
        _starts: &[u32],
        _spans: &[Span],
        _images: &[crate::stream::Image<'_>],
        _frame: u32,
    ) -> bool {
        false
    }
    fn scoped_mark_lost(&mut self, _idx: usize) {}
}

impl<F: Snapshots + Send + Clone> CacheStore for Store<F> {
    fn lookup_rewind(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        rewind_len: u32,
        shared: &[u32],
        starts: &[u32],
    ) -> Lookup {
        Store::lookup_rewind(self, prompt, history_len, rewind_len, shared, starts, &[])
    }
    fn lookup_rewind_spans(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        rewind_len: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Lookup {
        Store::lookup_rewind(self, prompt, history_len, rewind_len, shared, starts, spans)
    }
    #[allow(clippy::too_many_arguments)]
    fn lookup_user_spans(
        &mut self,
        prompt: &[u32],
        born: u32,
        history_len: u32,
        rewind_len: u32,
        user_end: u32,
        message_starts: &[u32],
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Lookup {
        let previous = std::mem::replace(&mut self.message_starts, message_starts.to_vec());
        let l = Store::lookup_user_frame(
            self, prompt, born, history_len, rewind_len, user_end, shared, starts, spans, &[], 0,
        );
        self.message_starts = previous;
        l
    }
    fn keep(
        &mut self,
        prompt: &[u32],
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
    ) -> bool {
        Store::keep(self, prompt, at, owner, starts, &[])
    }
    fn keep_spans(
        &mut self,
        prompt: &[u32],
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
    ) -> bool {
        Store::keep(self, prompt, at, owner, starts, spans)
    }
    fn resumed(&mut self, id: u64, prompt: &[u32], ok: bool) {
        Store::resumed(self, id, prompt, ok)
    }
    fn resumed_with_reason(
        &mut self,
        id: u64,
        prompt: &[u32],
        failure: Option<StoreError>,
    ) {
        Store::resumed_with_reason(self, id, prompt, failure);
    }
    fn release_entry(&mut self, id: u64) {
        Store::release(self, id)
    }
    fn reborrow(&mut self, serial: u64) -> Option<u64> {
        Store::reborrow(self, serial)
    }
    fn saved_ptr(&mut self, id: u64) -> *mut core::ffi::c_void {
        let e = self
            .entries
            .iter()
            .find(|e| e.id == id)
            .expect("the looked-up entry");
        F::saved_ptr(&e.saved)
    }
    fn entry_at(&self, id: u64) -> u32 {
        self.entry(id).at
    }
    fn rule_lookahead(&self) -> u32 {
        self.rules.lookahead
    }
    fn rule_warm_usable(&self) -> bool {
        self.rules.warm_usable
    }
    fn usable_at(&self, at: u32, starts: &[u32]) -> bool {
        self.usable(at, starts)
    }
    fn lookup_user_frame(
        &mut self,
        prompt: &[u32],
        born: u32,
        history_len: u32,
        rewind_len: u32,
        user_end: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
        frame: u32,
    ) -> Lookup {
        Store::lookup_user_frame(
            self, prompt, born, history_len, rewind_len, user_end, shared, starts, spans,
            images, frame,
        )
    }
    fn keep_born_frame(
        &mut self,
        prompt: &[u32],
        born: u32,
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
        frame: u32,
    ) -> bool {
        Store::keep_born_frame(
            self, prompt, born, at, owner, starts, spans, images, frame,
        )
    }
    fn warm_keep_end(
        &mut self,
        prompt: &[u32],
        born: u32,
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
        frame: u32,
        salt: Option<u64>,
        continuation: bool,
        request_gen: &mut u64,
    ) -> bool {
        let previous_salt = self.salt;
        self.salt = salt;
        if *request_gen == 0 {
            self.next_request += 1;
            *request_gen = self.next_request
                | if continuation { CONTINUATION_BIT } else { 0 };
        }
        let previous_gen = self.request_gen;
        self.request_gen = *request_gen;
        let kept = Store::keep_born_frame(
            self, prompt, born, at, owner, starts, spans, images, frame,
        );
        self.request_gen = previous_gen;
        self.salt = previous_salt;
        kept
    }
    fn set_lookup_scope(&mut self, salt: Option<u64>, message_starts: &[u32]) {
        self.salt = salt;
        self.message_starts = message_starts.to_vec();
    }
    fn entry_meta(&self, id: u64) -> Option<EntryMeta> {
        self.entries.iter().find(|e| e.id == id).map(|e| EntryMeta {
            id: e.id,
            serial: e.serial,
            at: e.at,
            expired: e.expired,
            tokens: e.tokens.clone(),
            salt: e.salt,
            decode_spans: e.decode_spans.clone(),
            images: e.images.clone(),
            image_frame: e.image_frame,
            bytes: e.bytes,
        })
    }
    fn entry_meta_by_serial(&self, serial: u64) -> Option<EntryMeta> {
        self.entries
            .iter()
            .find(|e| e.serial == serial && !e.expired)
            .map(|e| EntryMeta {
                id: e.id,
                serial: e.serial,
                at: e.at,
                expired: e.expired,
                tokens: e.tokens.clone(),
                salt: e.salt,
                decode_spans: e.decode_spans.clone(),
                images: e.images.clone(),
                image_frame: e.image_frame,
                bytes: e.bytes,
            })
    }
    fn entries_meta(&self) -> Vec<EntryMeta> {
        self.entries
            .iter()
            .map(|e| EntryMeta {
                id: e.id,
                serial: e.serial,
                at: e.at,
                expired: e.expired,
                tokens: e.tokens.clone(),
                salt: e.salt,
                decode_spans: e.decode_spans.clone(),
                images: e.images.clone(),
                image_frame: e.image_frame,
                bytes: e.bytes,
            })
            .collect()
    }
    fn set_reservation_guard(&mut self, guard: Option<crate::prompt_cache_reserve::Guard>) {
        self.reservation_guard = guard;
    }
    fn set_keep_others(&mut self, on: bool) {
        self.keep_others = on;
    }
    fn held_bytes(&self) -> u64 {
        self.held
    }
    fn budget_total(&self) -> u64 {
        self.budget
    }
    fn most_entries(&self) -> usize {
        self.most
    }
    fn entry_count(&self) -> usize {
        self.entries.len()
    }
    fn bump_failed(&mut self) {
        self.counts.failed += 1;
    }
    fn family_bytes(&self, at: u32) -> u64 {
        self.family.bytes(at)
    }
    fn family_has_trim(&self) -> bool {
        self.family.has_trim()
    }
    fn spare_bytes(&mut self) -> u64 {
        self.spare()
    }
    fn evictable_room(
        &mut self,
        skip: Option<u64>,
        prompt: &[u32],
    ) -> crate::prompt_cache_reserve::Room {
        crate::prompt_cache_reserve::evictable(self, skip, prompt)
    }
    fn keep_others_on(&self) -> bool {
        self.keep_others
    }
    fn salt_scope(&self) -> Option<u64> {
        self.salt
    }
    fn set_salt_scope(&mut self, salt: Option<u64>) {
        self.salt = salt;
    }
    fn message_starts_scope(&self) -> Vec<u32> {
        self.message_starts.clone()
    }
    fn set_message_starts_scope(&mut self, starts: &[u32]) {
        self.message_starts = starts.to_vec();
    }
    fn request_generation(&self) -> u64 {
        self.request_gen
    }
    fn set_request_generation(&mut self, generation: u64) {
        self.request_gen = generation;
    }
    fn mint_request_gen(&mut self, continuation: bool) -> u64 {
        self.next_request += 1;
        self.next_request | if continuation { CONTINUATION_BIT } else { 0 }
    }
    fn take_reservation_guard(&mut self) -> Option<crate::prompt_cache_reserve::Guard> {
        self.reservation_guard.take()
    }
    fn clear(&mut self) {
        Store::clear(self)
    }
    fn counts_kept(&self) -> u64 {
        self.counts.kept
    }
    fn prefix_find_at(
        &mut self,
        salt: Option<u64>,
        key: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> u32 {
        let previous = self.salt;
        self.salt = salt;
        let have = self
            .find(key, starts, spans)
            .map_or(0, |id| self.entry(id).at);
        self.salt = previous;
        have
    }
    fn prefix_min_gap(&self) -> u32 {
        self.rules.min_gap
    }
    fn prefix_most(&self) -> usize {
        self.most
    }
    fn prefix_would_serve(
        &self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
        kept: &[u32],
        kept_spans: &[Span],
        at: u32,
    ) -> bool {
        Store::would_serve(self, prompt, starts, spans, kept, kept_spans, at)
    }
    fn set_hold(&mut self, hold: bool) {
        self.hold = hold;
    }
    fn shed(&mut self, mark: u64) -> bool {
        crate::prompt_cache_shed::shed(self, mark)
    }
    fn budget_bytes(&self) -> u64 {
        self.budget
    }
    fn report(&mut self, prompt: usize, from: u32, kept: u64, now: i128) {
        crate::prompt_cache_report::report(self, prompt, from, kept, now);
    }
    fn fetch_disk_present(&self) -> bool {
        Store::fetch_disk_present(self)
    }
    fn fetch_sweep(&mut self, named: &dyn Fn(tensorfold_core::rows_chain::Name) -> bool) {
        Store::fetch_sweep_ops(self, named)
    }
    fn fetch_ensure(
        &mut self,
        notify: crate::rows_prefetch::Notify,
    ) -> Option<Arc<crate::rows_prefetch::Prefetch>> {
        Store::fetch_ensure_ops(self, notify)
    }
    fn fetch_reap(&mut self) {
        Store::fetch_reap_ops(self)
    }
    fn fetch_writing(
        &mut self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Option<tensorfold_core::rows_chain::Name> {
        Store::fetch_writing_ops(self, prompt, starts, spans)
    }
    fn fetch_start(
        &mut self,
        f: &crate::rows_prefetch::Prefetch,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Option<tensorfold_core::rows_chain::Name> {
        Store::fetch_start_ops(self, f, prompt, starts, spans)
    }
    fn fetch_worker_names(&self, name: tensorfold_core::rows_chain::Name) -> bool {
        Store::fetch_worker_names_ops(self, name)
    }
    fn fetch_prefetch(&self) -> Option<Arc<crate::rows_prefetch::Prefetch>> {
        Store::fetch_prefetch_ops(self)
    }
    fn rows_step(&mut self, budget_ns: i128) -> bool {
        Store::rows_step(self, budget_ns)
    }
    fn rows_drain(&mut self, deadline: i128) -> usize {
        Store::rows_drain(self, deadline)
    }
    fn rows_prefilled(&mut self, tokens: usize, ns: i128) {
        Store::rows_prefilled(self, tokens, ns)
    }
    fn rows_expiry_due(&self) -> bool {
        Store::rows_expiry_due(self)
    }
    fn rows_expire(&mut self, force: bool) {
        Store::rows_expire(self, force)
    }
    fn rows_ready(&self) -> bool {
        Store::rows_ready(self)
    }
    fn rows_sync_writes(&self) -> bool {
        Store::rows_sync_writes(self)
    }
    fn rows_flush(&mut self, deadline: i128) -> usize {
        Store::rows_flush(self, deadline)
    }
    fn imprint_answer(
        &mut self,
        ask: &mut crate::rows_ask::Ask,
        keys: crate::rows_ask::Keys,
        decoded_rows: bool,
    ) {
        if ask.op.handover() {
            crate::handover_engine::answer(self, ask, decoded_rows);
        } else {
            ask.answer(Some(self), keys);
        }
    }
    fn scopes_clear(&mut self) {
        Store::scopes_clear(self)
    }
    fn scopes_pressure(&mut self, hold: bool, mark: &dyn Fn(u64) -> u64) {
        Store::scopes_pressure(self, hold, mark)
    }
    fn scopes_deinit(&mut self) {
        Store::scopes_deinit(self)
    }
    fn scope_count(&self) -> usize {
        Store::scope_count(self)
    }
    fn repeat_note(&mut self, tokens: &[u32]) {
        let min = self.rules.repeat_min;
        self.repeat_log.note(min, tokens);
    }
    fn repeat_keyed(&self) -> bool {
        self.rules.repeat_keyed
    }
    fn scoped_slot(&self, scope: u64) -> Option<usize> {
        Store::scoped_slot(self, scope)
    }
    fn scoped_dropped(&self, idx: usize) -> bool {
        Store::scoped_dropped(self, idx)
    }
    fn scoped_gone(&self, idx: usize) -> bool {
        Store::scoped_gone(self, idx)
    }
    fn scoped_acquire(&mut self, idx: usize) {
        Store::scoped_acquire(self, idx)
    }
    fn scoped_release(&mut self, idx: usize) {
        Store::scoped_release(self, idx)
    }
    #[allow(clippy::too_many_arguments)]
    fn scoped_lookup(
        &mut self,
        idx: usize,
        prompt: &[u32],
        born: u32,
        history_len: u32,
        rewind_len: u32,
        user_end: u32,
        message_starts: &[u32],
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
        frame: u32,
    ) -> Lookup {
        Store::scoped_lookup(
            self, idx, prompt, born, history_len, rewind_len, user_end, message_starts, shared,
            starts, spans, images, frame,
        )
    }
    fn scoped_saved_ptr(&mut self, idx: usize, id: u64) -> *mut core::ffi::c_void {
        Store::scoped_saved_ptr(self, idx, id)
    }
    fn scoped_entry_at(&self, idx: usize, id: u64) -> u32 {
        Store::scoped_entry_at(self, idx, id)
    }
    fn scoped_counts_kept(&self, idx: usize) -> u64 {
        Store::scoped_counts_kept(self, idx)
    }
    fn scoped_resumed(&mut self, idx: usize, id: u64, prompt: &[u32], ok: bool) {
        Store::scoped_resumed(self, idx, id, prompt, ok)
    }
    fn scoped_resumed_with_reason(
        &mut self,
        idx: usize,
        id: u64,
        prompt: &[u32],
        failure: Option<StoreError>,
    ) {
        Store::scoped_resumed_with_reason(self, idx, id, prompt, failure);
    }
    fn scoped_release_entry(&mut self, idx: usize, id: u64) {
        Store::scoped_release_entry(self, idx, id)
    }
    #[allow(clippy::too_many_arguments)]
    fn scoped_keep_born_frame(
        &mut self,
        idx: usize,
        prompt: &[u32],
        born: u32,
        at: u32,
        owner: *mut core::ffi::c_void,
        starts: &[u32],
        spans: &[Span],
        images: &[crate::stream::Image<'_>],
        frame: u32,
    ) -> bool {
        Store::scoped_keep_born_frame(
            self, idx, prompt, born, at, owner, starts, spans, images, frame,
        )
    }
    fn scoped_mark_lost(&mut self, idx: usize) {
        Store::scoped_mark_lost(self, idx)
    }
}

#[cfg(test)]
mod tests {
    //! The fake family and the upstream tests (prompt_cache_test.zig:21-
    //! 288, prompt_cache_rewind_test.zig:8-203, the learned cases :290-375),
    //! assertion for assertion — the single-rank learned fault cases in
    //! prompt_learn's tests, the peer pair with the fabric tranche.

    use super::*;
    pub use crate::prompt_cache_fake::{fresh, Fake};

    fn store(rules: Rules, budget: u64) -> (Fake, Store<Fake>) {
        // One shared fake: the test drives it, the store saves through it
        let fake = Fake::default();
        (fake.clone(), Store::new(fake, rules, budget))
    }

    /// Upstream: "a growing conversation resumes each turn where the last
    /// one's history ended, and equals a fresh pass" (prompt_cache_test.zig:21).
    #[test]
    fn a_growing_conversation_resumes_each_turn_where_the_last_ones_history_ended() {
        let (mut f, mut s) = store(Rules { lookahead: 1, min_prompt: 0, ..Default::default() }, 1 << 20);
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 9, 9]; // history 5, then a two-token generation prompt
        let p = s.begin(&t1, 5, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.from, 0);
        assert_eq!(p.marks, [5]);
        assert_eq!(fresh(&t1), f.pass(&mut s, &t1, &p));
        let t2: Vec<u32> = vec![1, 2, 3, 4, 5, 9, 7, 7, 6, 6, 9, 9]; // the reply and a tool result, history 10
        let p = s.begin(&t2, 10, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.from, 5);
        assert_eq!(p.marks, [10]);
        assert_eq!(fresh(&t2), f.pass(&mut s, &t2, &p));
        let edited: Vec<u32> = vec![1, 2, 3, 8, 5, 9, 7, 7, 6, 6, 9, 9]; // an earlier turn edited: nothing resumes past it
        let p = s.begin(&edited, 10, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.from, 0);
        assert_eq!(fresh(&edited), f.pass(&mut s, &edited, &p));
        assert_eq!(s.counts.hits, 1);
        assert_eq!(s.counts.misses, 2);
    }

    /// Upstream: "an entry keys its lookahead tokens" (prompt_cache_test.zig:47).
    #[test]
    fn an_entry_keys_its_lookahead_tokens() {
        let (mut f, mut s) = store(Rules { lookahead: 1, min_prompt: 0, ..Default::default() }, 1 << 20);
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 9];
        let p = s.begin(&t1, 4, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &t1, &p); // keeps [1 2 3 4] + 5
        assert!(s.find(&[1, 2, 3, 4, 6, 9], &[], &[]).is_none());
        assert_eq!(s.entry(s.find(&[1, 2, 3, 4, 5, 6], &[], &[]).unwrap()).at, 4);
        // The lookahead token must be in the prompt
        assert!(s.find(&[1, 2, 3, 4], &[], &[]).is_none());
    }

    /// Upstream: "planned families resume and keep only at the request's
    /// chunk starts" (prompt_cache_test.zig:62).
    #[test]
    fn planned_families_resume_and_keep_only_at_the_requests_chunk_starts() {
        let (mut f, mut s) = store(Rules { planned: true, min_prompt: 0, ..Default::default() }, 1 << 20);
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let p = s.begin(&t1, 7, &[], &[4, 6], std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, [6], "history 7 floored to the start at 6");
        f.pass(&mut s, &t1, &p);
        // 6 is not one of this prompt's starts
        assert!(s.find(&[1, 2, 3, 4, 5, 6, 7, 9], &[4], &[]).is_none());
        let i = s.find(&[1, 2, 3, 4, 5, 6, 7, 9], &[4, 6], &[]).unwrap();
        assert_eq!(s.entry(i).at, 6);
    }

    /// Upstream: "a planned family's own grid gives the starts when a
    /// request names none" (prompt_cache_test.zig:78).
    #[test]
    fn a_planned_familys_own_grid_gives_the_starts_when_a_request_names_none() {
        let (mut f, mut s) = store(
            Rules { lookahead: 1, planned: true, grid: 4, min_prompt: 0, ..Default::default() },
            1 << 20,
        );
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let p1 = s.begin(&t1, 7, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p1.marks, [4], "history 7 floored to the grid's 4");
        f.pass(&mut s, &t1, &p1);
        let t2: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14];
        // A request's own starts win over the grid
        assert!(s.find(&t2, &[6], &[]).is_none());
        let p2 = s.begin(&t2, 9, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p2.from, 4);
        assert_eq!(p2.marks, [8]);
        assert_eq!(fresh(&t2), f.pass(&mut s, &t2, &p2));
    }

    /// Upstream: "eviction frees a conversation's superseded state first,
    /// then the oldest; a state past the budget is refused"
    /// (prompt_cache_test.zig:98).
    #[test]
    fn eviction_frees_a_superseded_state_first_then_the_oldest() {
        // Fake bytes: 100 + at
        let (mut f, mut s) = store(Rules { min_prompt: 0, ..Default::default() }, 330);
        let other: Vec<u32> = vec![5, 5, 5, 5];
        let p = s.begin(&other, 3, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &other, &p); // 103 bytes
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
        let p = s.begin(&t1, 4, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &t1, &p); // 104: 207 held
        let t2: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let p = s.begin(&t2, 6, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &t2, &p); // 106 more: 313
        assert_eq!(s.entries().len(), 3);
        let t3: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let p = s.begin(&t3, 8, &[], &[], std::ptr::null_mut(), &[]);
        // 108: t1's state (extended by later turns) goes first
        f.pass(&mut s, &t3, &p);
        assert_eq!(s.entries().len(), 3);
        assert!(s.find(&other, &[], &[]).is_some());
        let i = s.find(&t3, &[], &[]).unwrap();
        assert_eq!(s.entry(i).at, 8);
        let big: Vec<u32> = vec![7; 300];
        let p = s.begin(&big, 299, &[], &[], std::ptr::null_mut(), &[]);
        // 399 > 330: refused, nothing evicted
        f.pass(&mut s, &big, &p);
        assert_eq!(s.counts.refused, 1);
        assert_eq!(s.entries().len(), 3);
        assert!(s.held() <= s.budget());
        assert_eq!(s.entries().len(), f.0.borrow().live);
    }

    /// Upstream: "a failed copy keeps nothing and a failed restore prefills
    /// from the start" (prompt_cache_test.zig:126).
    #[test]
    fn a_failed_copy_keeps_nothing_and_a_failed_restore_prefills_from_the_start() {
        let (mut f, mut s) = store(Rules { min_prompt: 0, ..Default::default() }, 1 << 20);
        f.0.borrow_mut().fail_save = true;
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
        let p = s.begin(&t1, 4, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &t1, &p);
        assert_eq!(s.entries().len(), 0);
        assert_eq!(s.counts.failed, 1);
        f.0.borrow_mut().fail_save = false;
        let p = s.begin(&t1, 4, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &t1, &p);
        assert_eq!(s.entries().len(), 1);
        f.0.borrow_mut().fail_restore = true;
        let t2: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7];
        let p = s.begin(&t2, 6, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.from, 0);
        // The entry that failed is gone
        assert_eq!(s.entries().len(), 0);
        assert_eq!(fresh(&t2), f.pass(&mut s, &t2, &p));
        assert_eq!(s.counts.failed, 2);
    }

    /// Upstream: "marks: the stable prefix with the last prompt and shared
    /// blocks, past the resume point, before the end"
    /// (prompt_cache_test.zig:149).
    #[test]
    fn the_stable_prefix_and_shared_blocks_past_the_resume_point() {
        let (_f, mut s) = store(
            Rules { lookahead: 1, min_gap: 2, min_prompt: 0, ..Default::default() },
            1 << 20,
        );
        let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let prev: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 0, 0];
        assert_eq!(s.marks(&prompt, 0, 10, &[3, 12, 0], &[], &prev), [3, 7, 10]);
        assert_eq!(s.marks(&prompt, 7, 10, &[3], &[], &prev), [10]);
        // A raw prompt keeps nothing
        assert_eq!(s.marks(&prompt, 0, 0, &[], &[], &[]), Vec::<u32>::new());
        // A block next to the history
        assert_eq!(s.marks(&prompt, 0, 10, &[9], &[], &[]), [10]);
        // Resumed next to the history: kept
        assert_eq!(s.marks(&prompt, 9, 10, &[], &[], &[]), [10]);
        s.rules_mut().warm = Warm::On; // replies prefilled in the background: the resumed state serves the next turn
        assert_eq!(s.marks(&prompt, 9, 10, &[], &[], &[]), Vec::<u32>::new());
        // From the start the history's mark stays
        assert_eq!(s.marks(&prompt, 0, 1, &[], &[], &[]), [1]);
    }

    /// Upstream: "prompts under min_prompt keep nothing ... longer ones keep
    /// as before" (prompt_cache_test.zig:169).
    #[test]
    fn prompts_under_min_prompt_keep_nothing() {
        let (mut f, mut s) = store(Rules { lookahead: 1, min_prompt: 8, ..Default::default() }, 1 << 20);
        // 7 tokens, history 5
        let short: Vec<u32> = vec![1, 2, 3, 4, 5, 9, 9];
        let p = s.begin(&short, 5, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, Vec::<u32>::new());
        assert_eq!(fresh(&short), f.pass(&mut s, &short, &p));
        assert_eq!(s.entries().len(), 0);
        // 10 tokens: the next turn keeps its history, resuming nothing
        let long: Vec<u32> = vec![1, 2, 3, 4, 5, 9, 7, 7, 9, 9];
        let q = s.begin(&long, 8, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(q.from, 0);
        assert_eq!(q.marks, [8]);
        assert_eq!(fresh(&long), f.pass(&mut s, &long, &q));
        let i = s.find(&[1, 2, 3, 4, 5, 9, 7, 7, 9, 9, 4], &[], &[]).unwrap();
        assert_eq!(s.entry(i).at, 8);
    }

    /// Upstream: "a shared system cut outlives its own conversation's
    /// turns" (prompt_cache_test.zig:217).
    #[test]
    fn a_shared_system_cut_outlives_its_own_conversations_turns() {
        // Bytes 100 + at
        let (mut f, mut s) = store(
            Rules { min_prompt: 0, min_gap: 1, ..Default::default() },
            600,
        );
        // Cold prompts first
        for c in [vec![9u32; 30], vec![8u32; 30]] {
            let p = s.begin(&c, 29, &[], &[], std::ptr::null_mut(), &[]);
            f.pass(&mut s, &c, &p);
            assert!(s.held() <= s.budget());
        }
        let conv: Vec<u32> = (1..=45u32).collect();
        for (len, history) in [(25u32, 24u32), (35, 34), (45, 44)] {
            let c = &conv[..len as usize];
            let p = s.begin(c, history, &[20], &[], std::ptr::null_mut(), &[]);
            f.pass(&mut s, c, &p);
            assert!(s.held() <= s.budget());
        }
        let c3: Vec<u32> = vec![7; 60];
        let p = s.begin(&c3, 59, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &c3, &p);
        assert!(s.held() <= s.budget());
        let mut other: Vec<u32> = conv[..20].to_vec();
        other.extend((90..95).collect::<Vec<u32>>());
        let plan = s.begin(&other, 24, &[20], &[], std::ptr::null_mut(), &[]);
        // The cut survived the first conversation's turns
        assert_eq!(plan.from, 20);
        assert_eq!(fresh(&other), f.pass(&mut s, &other, &plan));
        assert!(s.held() <= s.budget());
    }

    // ------------------------------------------------------------------
    // The rewind tests (prompt_cache_rewind_test.zig)

    /// Upstream: "editing the latest user resumes the private rewind"
    /// (prompt_cache_rewind_test.zig:8).
    #[test]
    fn editing_the_latest_user_resumes_the_private_rewind() {
        let (mut f, mut s) = store(Rules { lookahead: 1, min_prompt: 0, ..Default::default() }, 211);
        let first: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let p = s.begin_rewind(&first, 8, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, [3, 8]);
        assert_eq!(fresh(&first), f.pass(&mut s, &first, &p));
        assert_eq!(s.entries().len(), 2);
        assert!(s.entries().iter().all(|e| !e.shared));
        assert_eq!(s.shared_keys_len(), 0);
        let edited: Vec<u32> = vec![1, 2, 3, 4, 50, 6, 7, 8, 9, 10];
        let p = s.begin_rewind(&edited, 8, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.from, 3);
        assert_eq!(fresh(&edited), f.pass(&mut s, &edited, &p));
        assert_eq!(s.entries().len(), 2);
        assert_eq!(s.entry(s.find(&edited, &[], &[]).unwrap()).at, 8);
        assert_eq!(
            s.entry(s.find(&[1, 2, 3, 4, 51, 6, 7, 8, 9, 10], &[], &[]).unwrap()).at,
            3
        );
    }

    /// Upstream: "one state budget keeps the endpoint before the rewind"
    /// (prompt_cache_rewind_test.zig:33).
    #[test]
    fn one_state_budget_keeps_the_endpoint_before_the_rewind() {
        let (mut f, mut s) = store(Rules { lookahead: 1, min_prompt: 0, ..Default::default() }, 110);
        let first: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let p = s.begin_rewind(&first, 8, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, [8]);
        f.pass(&mut s, &first, &p);
        assert_eq!(s.entries()[0].at, 8);
    }

    /// Upstream: "planned rewind floors after lookahead and short user turns
    /// bypass min_gap" (prompt_cache_rewind_test.zig:45).
    #[test]
    fn planned_rewind_floors_after_lookahead() {
        let (mut f, mut s) = store(
            Rules { planned: true, lookahead: 1, min_prompt: 0, ..Default::default() },
            1 << 20,
        );
        let first: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let starts = [3u32, 6, 8];
        let p = s.begin_rewind(&first, 9, 5, &[], &starts, std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, [3, 8]);
        assert_eq!(fresh(&first), f.pass(&mut s, &first, &p));
        let edited: Vec<u32> = vec![1, 2, 3, 4, 50, 6, 7, 8, 9, 10, 11, 12];
        let i = s.find(&edited, &starts, &[]).unwrap();
        assert_eq!(s.entry(i).at, 3);
    }

    /// Upstream: "warm endpoint retains the rewind when two states fit"
    /// (prompt_cache_rewind_test.zig:60).
    #[test]
    fn warm_endpoint_retains_the_rewind_when_two_states_fit() {
        let (mut f, mut s) = store(Rules { warm: Warm::On, min_prompt: 0, ..Default::default() }, 214);
        let warm: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let p = s.begin_rewind(&warm, warm.len() as u32, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, [4]);
        f.pass(&mut s, &warm, &p);
        assert!(s.keep(&warm, warm.len() as u32, std::ptr::null_mut(), &[], &[]));
        assert_eq!(s.entries().len(), 2);
        let edited: Vec<u32> = vec![1, 2, 3, 4, 50, 6, 7, 8, 9, 10, 11];
        let resumed = s.begin_rewind(&edited, 10, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(resumed.from, 4);
        assert_eq!(fresh(&edited), f.pass(&mut s, &edited, &resumed));
    }

    /// Upstream: "a grid family keeps its rewind on the grid, and an edit
    /// resumes there equal to a fresh pass"
    /// (prompt_cache_rewind_test.zig:75).
    #[test]
    fn a_grid_family_keeps_its_rewind_on_the_grid() {
        let (mut f, mut s) = store(
            Rules { lookahead: 1, planned: true, grid: 4, min_prompt: 0, ..Default::default() },
            1 << 20,
        );
        let first: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        // No request starts: the grid's
        let p = s.begin_rewind(&first, 10, 7, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, [4, 8]);
        assert_eq!(fresh(&first), f.pass(&mut s, &first, &p));
        let edited: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 50, 9, 10, 11, 12];
        let q = s.begin_rewind(&edited, 10, 7, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(q.from, 4);
        assert_eq!(fresh(&edited), f.pass(&mut s, &edited, &q));
        for e in s.entries() {
            assert_eq!(e.at % 4, 0);
        }
    }

    /// Upstream: "a state kept past the pass's marks evicts the rewind last
    /// instead of failing the keep" (prompt_cache_rewind_test.zig:93).
    #[test]
    fn a_state_kept_past_the_marks_evicts_the_rewind_last() {
        let (mut f, mut s) = store(Rules { lookahead: 1, min_prompt: 0, ..Default::default() }, 215);
        let turn: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let p = s.begin_rewind(&turn, 8, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, [3, 8]);
        f.pass(&mut s, &turn, &p);
        // A reply's state, as the serial host keeps it after decode
        let mut replied = turn.clone();
        replied.extend_from_slice(&[11, 12, 13, 14]);
        f.0.borrow_mut().at = 13;
        assert!(s.keep(&replied, 13, std::ptr::null_mut(), &[], &[]));
        assert!(s.held() <= s.budget());
        assert_eq!(s.entries().len(), 1);
        assert_eq!(s.entries()[0].at, 13);
    }

    /// Upstream: "a first turn's rewind on the system cut stays a shared
    /// cut" (prompt_cache_rewind_test.zig:110).
    #[test]
    fn a_first_turns_rewind_on_the_system_cut_stays_a_shared_cut() {
        let (mut f, mut s) = store(
            Rules { lookahead: 1, planned: true, min_prompt: 0, min_gap: 1, ..Default::default() },
            1 << 20,
        );
        // A system block, the user's text from 4, the generation prompt at 7
        let turn: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        // The server's cut before the conversation's own text, and the
        // generation prompt
        let starts = [3u32, 7];
        let p = s.begin_rewind(&turn, 7, 4, &[4], &starts, std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, [3, 7]);
        f.pass(&mut s, &turn, &p);
        let cut = s.entries().iter().find(|e| e.at == 3).expect("the cut state");
        assert!(cut.shared);
    }

    /// Upstream: "a history state past the budget is still counted refused
    /// when the rewind is kept" (prompt_cache_rewind_test.zig:126).
    #[test]
    fn a_history_state_past_the_budget_is_counted_refused() {
        let (mut f, mut s) = store(Rules { lookahead: 1, min_prompt: 0, ..Default::default() }, 105);
        // The history at 8 needs 108
        let turn: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let p = s.begin_rewind(&turn, 8, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, [3]);
        assert_eq!(s.counts.refused, 1);
        assert_eq!(fresh(&turn), f.pass(&mut s, &turn, &p));
    }

    /// Upstream: "a rewind under min_gap past the resume point keeps no
    /// copy: the resumed state serves the edit and goes last"
    /// (prompt_cache_rewind_test.zig:140).
    #[test]
    fn a_rewind_under_min_gap_keeps_no_copy() {
        let (mut f, mut s) = store(
            Rules { warm: Warm::On, min_prompt: 0, min_gap: 4, ..Default::default() },
            222,
        );
        let before: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let p0 = s.begin(&before, 6, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &before, &p0); // the state a turn resumes, as a reply's
        let turn: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]; // the user's text from 8, two tokens past it
        let p = s.begin_rewind(&turn, 11, 8, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.from, 6);
        assert_eq!(p.marks, [11]);
        assert_eq!(fresh(&turn), f.pass(&mut s, &turn, &p));
        let mut replied = turn.clone();
        replied.extend_from_slice(&[13, 14]);
        f.0.borrow_mut().at = 13;
        assert!(s.keep(&replied, 13, std::ptr::null_mut(), &[], &[]));
        assert!(s.held() <= s.budget());
        let edited: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 50, 10, 11, 12];
        let q = s.begin_rewind(&edited, 11, 8, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(q.from, 6);
        assert_eq!(fresh(&edited), f.pass(&mut s, &edited, &q));
    }

    /// Upstream: "the warm pass after a turn keeps that turn's rewind state,
    /// though it resumes later: the edit still resumes there"
    /// (prompt_cache_rewind_test.zig:160).
    #[test]
    fn the_warm_pass_keeps_that_turns_rewind_state() {
        let (mut f, mut s) = store(
            Rules { warm: Warm::On, min_prompt: 0, min_gap: 4, ..Default::default() },
            230,
        );
        let before: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let p0 = s.begin(&before, 6, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &before, &p0);
        let turn: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]; // resumes at 6, the user's text from 8
        let p1 = s.begin_rewind(&turn, 11, 8, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &turn, &p1);
        let mut replied = turn.clone();
        replied.extend_from_slice(&[13, 14]);
        f.0.borrow_mut().at = 13;
        assert!(s.keep(&replied, 13, std::ptr::null_mut(), &[], &[])); // the reply's state
        let mut warm = replied.clone();
        warm.push(15); // the next turn's opening, prefilled in the background from the reply's state
        let w = s.begin_rewind(&warm, warm.len() as u32, 8, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(w.from, 13);
        f.0.borrow_mut().at = 15;
        assert!(s.keep(&warm, 15, std::ptr::null_mut(), &[], &[]));
        assert!(s.held() <= s.budget());
        let edited: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 50, 10, 11, 12];
        let q = s.begin_rewind(&edited, 11, 8, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(q.from, 6);
        assert_eq!(fresh(&edited), f.pass(&mut s, &edited, &q));
    }

    /// Upstream's learned end-to-end (prompt_cache_test.zig:290): a
    /// learned harness state outlives its store — a fresh session on a new
    /// one resumes it from disk, equal to a fresh pass.
    #[test]
    fn a_learned_harness_state_outlives_its_store() {
        use crate::prompt_imprint::{key_of, Imprint};
        let root = std::env::temp_dir()
            .join(format!("tf-learn-test-{}", std::process::id()))
            .to_str()
            .unwrap()
            .to_string();
        let rules = Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            ..Default::default()
        };
        let harness = [7, 7, 7, 7, 7, 7]; // shared by every session: a state at 5 reads it all (lookahead 1)
        let key = key_of(&harness);
        {
            let im = Imprint::open(&root, 3, 1 << 30).unwrap();
            let mut fake = Fake::default().learned();
            let mut s = Store::new(fake.clone(), rules, 1 << 20).with_imprint(im);
            let mut first = harness.to_vec();
            first.extend_from_slice(&[1, 2, 9]);
            let p = s.begin(&first, 8, &[5], &[], std::ptr::null_mut(), &[]);
            assert_eq!(fresh(&first), fake.pass(&mut s, &first, &p));
            assert!(s.imprint().unwrap().has(key));
        }
        // A new server reads the index back
        let again = Imprint::open(&root, 3, 1 << 30).unwrap();
        let mut fake = Fake::default().learned();
        let mut s = Store::new(fake.clone(), rules, 1 << 20).with_imprint(again);
        let mut second = harness.to_vec();
        second.extend_from_slice(&[3, 4, 9]);
        let p = s.begin(&second, 8, &[5], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.from, 5, "the fresh store resumed the learned state");
        assert_eq!(fresh(&second), fake.pass(&mut s, &second, &p));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream's learned cap (prompt_cache_test.zig:320): past the cap the
    /// least recently used state is forgotten — and a file that no longer
    /// reads is too, its state unlearned and learned again by a fresh
    /// pass.
    #[test]
    fn past_the_learned_cap_the_least_recently_used_state_is_forgotten() {
        use crate::prompt_imprint::{key_of, Imprint};
        let root = std::env::temp_dir()
            .join(format!("tf-learn-cap-{}", std::process::id()))
            .to_str()
            .unwrap()
            .to_string();
        let rules = Rules {
            lookahead: 1,
            min_prompt: 0,
            min_gap: 1,
            ..Default::default()
        };
        let one = [7, 7, 7, 7, 7, 7];
        let two = [8, 8, 8, 8, 8, 8];
        // One state plus the conservative index/header allowance fits
        let im = Imprint::open(&root, 3, 440).unwrap();
        let mut fake = Fake::default().learned();
        let mut s = Store::new(fake.clone(), rules, 1 << 20).with_imprint(im);
        let mut p1 = one.to_vec();
        p1.extend_from_slice(&[1, 9]);
        let p = s.begin(&p1, 7, &[5], &[], std::ptr::null_mut(), &[]);
        assert_eq!(fresh(&p1), fake.pass(&mut s, &p1, &p));
        let mut p2 = two.to_vec();
        p2.extend_from_slice(&[1, 9]);
        let p = s.begin(&p2, 7, &[5], &[], std::ptr::null_mut(), &[]);
        assert_eq!(fresh(&p2), fake.pass(&mut s, &p2, &p));
        {
            let im = s.imprint().unwrap();
            assert!(im.has(key_of(&two)));
            assert!(!im.has(key_of(&one)));
            // Its file went too
            assert!(!std::path::Path::new(&format!(
                "{}/{:016x}.bin",
                im.dir,
                key_of(&one)
            ))
            .exists());
        }
        // A file lost behind the store's back
        let dir = s.imprint().unwrap().dir.clone();
        let _ = std::fs::remove_file(format!("{}/{:016x}.bin", dir, key_of(&two)));
        drop(s);
        // The read fails: a fresh pass, and the unreadable state is
        // forgotten — then learned again by that pass
        let im = Imprint::open(&root, 3, 440).unwrap();
        let mut fake = Fake::default().learned();
        let mut t = Store::new(fake.clone(), rules, 1 << 20).with_imprint(im);
        let mut p3 = two.to_vec();
        p3.extend_from_slice(&[2, 9]);
        let plan = t.begin(&p3, 7, &[5], &[], std::ptr::null_mut(), &[]);
        assert_eq!(plan.from, 0, "the unreadable state is not resumed");
        assert!(!t.imprint().unwrap().has(key_of(&two)));
        assert_eq!(fresh(&p3), fake.pass(&mut t, &p3, &plan));
        assert!(
            t.imprint().unwrap().has(key_of(&two)),
            "learned again by that pass"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
    /// The port adds this walk: an entry's dashboard record starts now, a
    /// re-keep touches it and a resume counts a hit; the store's dashboard
    /// fields start empty.
    #[test]
    fn the_dashboard_record_keeps_times_and_resumes() {
        let mut seen = Seen::now();
        assert_eq!(seen.created_ms, seen.last_ms);
        assert_eq!(seen.hits, 0);
        assert_eq!(seen.touch(7), 7);
        assert_eq!((seen.hit(8), seen.hits), (8, 1));
        // the dashboard's name stem: hashed when named, empty otherwise
        let named = Seen::of(&[1, 2, 3, 4], &[], 4, true);
        assert_ne!(named.id, [0; 16]);
        assert_eq!(Seen::of(&[1, 2, 3, 4], &[], 4, false).id, [0; 16]);
        let (_f, s) = store(Rules::default(), 1 << 20);
        assert_eq!(s.miss_counts, [0; tensorfold_core::engine_status::MISS_REASON_NAMES.len()]);
        assert!(!s.hold);
    }

    /// The port adds this walk: a lookup borrows its entry, and a resume or a
    /// release gives it back.
    #[test]
    fn a_lookup_borrows_its_entry_until_resumed_or_released() {
        let (mut f, mut s) = store(Rules { lookahead: 1, min_prompt: 0, ..Default::default() }, 1 << 20);
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 9, 9];
        let p = s.begin(&t1, 5, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &t1, &p);
        let l = s.lookup_rewind(&t1, 5, 0, &[], &[], &[]);
        let id = l.entry.unwrap();
        assert_eq!(s.entry(id).borrowers, 1);
        s.resumed(id, &t1, true);
        assert_eq!(s.entry(id).borrowers, 0);
        let l = s.lookup_rewind(&t1, 5, 0, &[], &[], &[]);
        let id = l.entry.unwrap();
        assert_eq!(s.entry(id).borrowers, 1);
        s.release(id);
        assert_eq!(s.entry(id).borrowers, 0);
    }

    /// The port adds this walk: the position index is the entries longest
    /// first (insertion order for equals), and a removal keeps them equal.
    #[test]
    fn the_position_index_follows_the_entries() {
        let (mut f, mut s) =
            store(Rules { lookahead: 1, min_prompt: 0, ..Default::default() }, 1 << 20);
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 9, 9];
        let p = s.begin(&t1, 5, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &t1, &p);
        let t2: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let p = s.begin(&t2, 6, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &t2, &p);
        assert_eq!(s.by_position.len(), s.entries.len());
        let mut want: Vec<u64> = s.entries.iter().map(|e| e.id).collect();
        want.sort_by_key(|id| std::cmp::Reverse(s.entry(*id).at));
        assert_eq!(s.by_position, want);
        // removing an entry keeps the index and the entries equal
        let gone = s.entries[0].tokens.clone();
        s.entries[0].removed_as = crate::prompt_cache_miss::Reason::Evicted;
        s.remove(0);
        assert_eq!(s.by_position.len(), s.entries.len());
        assert!(s.by_position.iter().all(|id| s.entries.iter().any(|e| e.id == *id)));
        // and its identity goes to the miss ring
        let rec = s.ring.held(&gone).unwrap();
        assert_eq!(rec.cause, crate::prompt_cache_miss::Reason::Evicted);
    }

    /// The port adds this walk: an entry's image record matches a query only
    /// under the same frame and the same identities.
    #[test]
    fn an_entrys_images_match_the_query_under_its_frame() {
        let (mut f, mut s) =
            store(Rules { lookahead: 1, min_prompt: 0, ..Default::default() }, 1 << 20);
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 9, 9];
        let p = s.begin(&t1, 5, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &t1, &p);
        let img = crate::cache_images::Identity { at: 2, tokens: 2, gh: 1, gw: 1, hash: 7 };
        let stream_img = crate::stream::Image {
            pixels: &[],
            gh: 1,
            gw: 1,
            at: 2,
            tokens: 2,
            content_size: None,
            hash: 7,
        };
        s.entries[0].images = vec![img];
        s.entries[0].image_frame = 3;
        assert!(crate::cache_images::matches(&s.entries[0], &[stream_img], 3));
        assert!(!crate::cache_images::matches(&s.entries[0], &[stream_img], 2)); // another frame
        let other = crate::stream::Image { hash: 9, ..stream_img };
        assert!(!crate::cache_images::matches(&s.entries[0], &[other], 3)); // another picture
    }

    /// The port adds this walk for `prompt_cache_fit.zig`: a mark past the
    /// whole budget is refused once and its note names the over-budget setting.
    #[test]
    fn fitting_refuses_a_mark_past_the_budget_and_names_the_setting() {
        use tensorfold_core::prompt_cache_note::{Heard, SINK};
        let heard = std::rc::Rc::new(std::cell::RefCell::new(Heard::default()));
        SINK.with(|s| *s.borrow_mut() = Some(heard.clone()));
        let (_f, mut s) = store(Rules { min_prompt: 0, ..Default::default() }, 100);
        s.over = " (raise --cache-budget)".to_string();
        let prompt: Vec<u32> = vec![1, 2, 3, 4, 5];
        let p = s.begin(&prompt, 4, &[], &[], std::ptr::null_mut(), &[]);
        SINK.with(|s| *s.borrow_mut() = None);
        assert!(p.marks.is_empty());
        assert_eq!(s.counts.refused, 1);
        assert_eq!(
            heard.borrow().text(),
            "kept nothing at 4 tokens: 0 MiB passes the 0 MiB budget (raise --cache-budget)\n"
        );
        // A held store plans no new mark and counts no refusal.
        let (_f2, mut held) = store(Rules { min_prompt: 0, ..Default::default() }, 1 << 20);
        held.hold = true;
        let prompt: Vec<u32> = vec![1, 2, 3, 4, 5];
        let p = held.begin(&prompt, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert!(p.marks.is_empty());
        assert_eq!(held.counts.refused, 0);
    }

    /// Upstream: "a kept state grows only into what the budget leaves, and
    /// evicts nothing to do it" (prompt_cache_test.zig:395).
    #[test]
    fn a_kept_state_grows_only_into_what_the_budget_leaves_and_evicts_nothing() {
        let (mut f, mut s) = store(Rules { min_prompt: 0, ..Default::default() }, 330);
        let t1: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
        let p = s.begin(&t1, 4, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &t1, &p); // 104
        let t2: Vec<u32> = vec![9, 9, 9, 9, 9, 9];
        let p = s.begin(&t2, 5, &[], &[], std::ptr::null_mut(), &[]);
        f.pass(&mut s, &t2, &p); // 105: 209 held, 121 left
        let e1 = s.find(&t1, &[], &[]).expect("the kept state");
        let target = <Fake as Snapshots>::saved_ptr(&s.entry(e1).saved) as usize;
        assert!(s.grow_ptr(target, 100)); // 309 held
        assert_eq!(204, s.entry(e1).bytes);
        assert_eq!(309, s.held());
        assert!(!s.grow_ptr(target, 22)); // 331 would pass the budget: refused, and both states stay
        assert_eq!(2, s.entries().len());
        assert!(s.grow_ptr(target, 21)); // exactly the budget
        assert_eq!(s.budget(), s.held());
        assert!(!s.grow_ptr(0, 0)); // a state the store doesn't hold
    }


    /// Mirrors `zig/src/core/prompt_cache_fork_test.zig` (6 store-level
    /// walks): a re-sent document with a new question learns its fork on a
    /// miss, and the next question resumes it.
    mod fork_store_walks {
        use super::*;

        const SYS: [u32; 4] = [1, 2, 3, 4];
        const DOC: [u32; 16] = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25];
        const Q1: [u32; 2] = [91, 92];
        const Q2: [u32; 2] = [93, 94];
        const Q3: [u32; 2] = [95, 96];
        const TAIL: [u32; 2] = [70, 71];
        const HISTORY: u32 = SYS.len() as u32 + DOC.len() as u32 + Q1.len() as u32; // 22
        const FORK: u32 = SYS.len() as u32 + DOC.len() as u32; // 20

        fn prompt(q: &[u32; 2]) -> Vec<u32> {
            let mut p = Vec::new();
            p.extend_from_slice(&SYS);
            p.extend_from_slice(&DOC);
            p.extend_from_slice(q);
            p.extend_from_slice(&TAIL);
            p
        }

        /// Upstream `prompt_cache_fork_test.zig:21`.
        #[test]
        fn a_resent_document_learns_its_fork_on_a_miss_and_the_next_question_resumes_it() {
            let (mut f, mut s) = store(
                Rules { lookahead: 1, min_prompt: 0, fork: true, ..Default::default() },
                1 << 20,
            );
            let p1 = prompt(&Q1);
            let p2 = prompt(&Q2);
            let p3 = prompt(&Q3);
            let mut p = s.begin(&p1, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.from, 0);
            assert_eq!(p.marks, [HISTORY]);
            assert_eq!(fresh(&p1), f.pass(&mut s, &p1, &p));

            p = s.begin(&p2, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.from, 0);
            assert_eq!(p.marks, [FORK - 1, HISTORY]);
            assert_eq!(fresh(&p2), f.pass(&mut s, &p2, &p));

            p = s.begin(&p3, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.from, FORK - 1);
            assert_eq!(fresh(&p3), f.pass(&mut s, &p3, &p));
            assert_eq!(s.counts.hits, 1);
        }

        /// Upstream `prompt_cache_fork_test.zig:48`.
        #[test]
        fn two_salts_sharing_a_prefix_each_fork_only_from_their_own_kept_prompts() {
            let (mut f, mut s) = store(
                Rules { lookahead: 1, min_prompt: 0, fork: true, ..Default::default() },
                1 << 20,
            );
            let p1 = prompt(&Q1);
            let p2 = prompt(&Q2);
            let p3 = prompt(&Q3);
            // Salt 7's pass keeps the document's state; salt 8 cannot see it, so its fork stays empty.
            s.salt = Some(7);
            let mut p = s.begin(&p1, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.marks, [HISTORY]);
            assert_eq!(fresh(&p1), f.pass(&mut s, &p1, &p));

            s.salt = Some(8);
            p = s.begin(&p2, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.from, 0);
            assert_eq!(p.marks, [HISTORY]); // no fork mark: the kept prompt is another salt's
            assert_eq!(fresh(&p2), f.pass(&mut s, &p2, &p));

            // Salt 7 still learns its fork from its own kept prompt and its next question resumes it.
            s.salt = Some(7);
            p = s.begin(&p2, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.marks, [FORK - 1, HISTORY]);
            assert_eq!(fresh(&p2), f.pass(&mut s, &p2, &p));
            p = s.begin(&p3, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.from, FORK - 1);
            assert_eq!(fresh(&p3), f.pass(&mut s, &p3, &p));
            assert_eq!(s.counts.hits, 1);
        }

        /// Upstream `prompt_cache_fork_test.zig:80`.
        #[test]
        fn without_the_fork_rule_a_resent_document_keeps_no_state_to_resume() {
            let (mut f, mut s) = store(
                Rules { lookahead: 1, min_prompt: 0, min_gap: 1, ..Default::default() },
                1 << 20,
            );
            let p1 = prompt(&Q1);
            let p2 = prompt(&Q2);
            let p3 = prompt(&Q3);
            let mut p = s.begin(&p1, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(fresh(&p1), f.pass(&mut s, &p1, &p));
            p = s.begin(&p2, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.marks, [HISTORY]);
            assert_eq!(fresh(&p2), f.pass(&mut s, &p2, &p));
            p = s.begin(&p3, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.from, 0);
            assert_eq!(s.counts.hits, 0);
        }

        /// Upstream `prompt_cache_fork_test.zig:99`.
        #[test]
        fn a_follow_up_that_resumes_the_rewind_state_keeps_its_fork_near_the_history_as_it_is() {
            let (mut f, mut s) = store(
                Rules { lookahead: 1, min_prompt: 0, fork: true, ..Default::default() },
                1 << 20,
            );
            let rewind = SYS.len() as u32; // the start of the latest user message
            let p1 = prompt(&Q1);
            let p2 = prompt(&Q2);
            let p3 = prompt(&Q3);
            let mut p = s.begin_rewind(&p1, HISTORY, rewind, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.marks, [rewind - 1, HISTORY]);
            assert_eq!(fresh(&p1), f.pass(&mut s, &p1, &p));

            p = s.begin_rewind(&p2, HISTORY, rewind, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.from, rewind - 1);
            assert_eq!(p.marks, [FORK - 1, HISTORY]);
            assert_eq!(fresh(&p2), f.pass(&mut s, &p2, &p));

            p = s.begin_rewind(&p3, HISTORY, rewind, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.from, FORK - 1);
            assert_eq!(fresh(&p3), f.pass(&mut s, &p3, &p));
        }

        /// Upstream `prompt_cache_fork_test.zig:124`.
        #[test]
        fn a_planned_family_keeps_the_fork_on_its_grid_however_near_the_historys_mark() {
            let (mut f, mut s) = store(
                Rules {
                    lookahead: 1,
                    planned: true,
                    grid: 4,
                    min_prompt: 0,
                    fork: true,
                    ..Default::default()
                },
                1 << 20,
            );
            let p1 = prompt(&Q1);
            let p2 = prompt(&Q2);
            let p3 = prompt(&Q3);
            let mut p = s.begin(&p1, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.marks, [20]); // the history's 22 on the grid, keyed with the question's token
            assert_eq!(fresh(&p1), f.pass(&mut s, &p1, &p));

            // The fork's 19 snaps to 16, 4 from the history's 20 and nearer than min_gap: compared snapped, it keeps.
            p = s.begin(&p2, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.from, 0);
            assert_eq!(p.marks, [16, 20]);
            assert_eq!(fresh(&p2), f.pass(&mut s, &p2, &p));

            p = s.begin(&p3, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            assert_eq!(p.from, 16);
            assert_eq!(fresh(&p3), f.pass(&mut s, &p3, &p));
        }

        /// Upstream `prompt_cache_fork_test.zig:148`.
        #[test]
        fn a_miss_keeps_no_fork_where_the_prompts_part_before_half_the_history_or_share_nothing() {
            let (mut f, mut s) = store(
                Rules { lookahead: 1, min_prompt: 0, fork: true, ..Default::default() },
                1 << 20,
            );
            let p1 = prompt(&Q1);
            let p = s.begin(&p1, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
            let _ = f.pass(&mut s, &p1, &p);

            let mut early = Vec::new();
            early.extend_from_slice(&SYS[0..2]);
            early.extend_from_slice(&[8, 8]);
            early.extend_from_slice(&DOC);
            early.extend_from_slice(&Q1);
            early.extend_from_slice(&TAIL); // parts at 2, under half the history
            let other = vec![7u32; p1.len()]; // shares no token
            for prompt in [&early, &other] {
                let p = s.begin(prompt, HISTORY, &[], &[], std::ptr::null_mut(), &[]);
                assert_eq!(p.from, 0);
                assert_eq!(p.marks, [HISTORY]);
                assert_eq!(fresh(prompt), f.pass(&mut s, prompt, &p));
            }
        }
    }

    // ------------------------------------------------------------------
    // Branch tests (prompt_cache_branch_test.zig, 6 walks)

    /// A chat prompt: `base`, `n` new tokens of `seed`, then a 7-token
    /// generation prompt (its history is the rest).
    /// Upstream: `prompt_cache_branch_test.zig:8  fn chat`.
    fn branch_chat(base: &[u32], seed: u32, n: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(base.len() + n + 7);
        out.extend_from_slice(base);
        for i in 0..n {
            out.push(seed << 20 | i as u32);
        }
        for i in 0..7 {
            out.push(1000 + i as u32);
        }
        out
    }

    /// `n` tokens counting up from `from`.
    /// Upstream: `prompt_cache_branch_test.zig:20  fn seq`.
    fn branch_seq(n: usize, from: u32) -> Vec<u32> {
        (0..n as u32).map(|i| from + i).collect()
    }

    /// One request as a host runs it: begin (lookup, restore, room), then
    /// the pass keeping at every mark.
    /// Upstream: `prompt_cache_branch_test.zig:27  fn request`.
    fn branch_request(f: &mut Fake, s: &mut Store<Fake>, prompt: &[u32]) -> u32 {
        let p = s.begin(
            prompt,
            prompt.len() as u32 - 7,
            &[],
            &[],
            std::ptr::null_mut(),
            &[],
        );
        assert_eq!(fresh(prompt), f.pass(s, prompt, &p));
        p.from
    }

    /// Upstream: "a history every turn resumes stays kept when a 6k prompt
    /// needs room: its turns branch from it, not past it"
    /// (`prompt_cache_branch_test.zig:31`).
    #[test]
    fn branch_a_history_every_turn_resumes_stays_kept_when_a_6k_prompt_needs_room() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules::default(),
            310_000, // fake bytes 100 + at: three ~100k states and no 6k one
        );
        let history: Vec<u32> = (1..=100_117u32).collect();
        assert_eq!(0, branch_request(&mut f, &mut s, &branch_chat(&history, 0, 0)));
        for k in 1..3u32 {
            assert_eq!(
                100_117,
                branch_request(&mut f, &mut s, &branch_chat(&history, k, 2000))
            );
        }
        assert_eq!(3, s.entries.len());
        assert_eq!(0, s.counts.evicted);
        assert_eq!(
            0,
            branch_request(&mut f, &mut s, &branch_chat(&[], 9, 6000))
        );
        assert_eq!(1, s.counts.evicted); // the first turn's state went
        assert_eq!(
            100_117,
            branch_request(&mut f, &mut s, &branch_chat(&history, 3, 2000))
        );
        assert!(s.held() <= s.budget());
        assert_eq!(s.entries.len(), f.0.borrow().live);
    }

    /// Upstream: "a state resumed once and then extended is still superseded:
    /// a conversation that moved on frees it first"
    /// (`prompt_cache_branch_test.zig:54`).
    #[test]
    fn branch_a_state_resumed_once_and_then_extended_is_still_superseded() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { min_prompt: 0, min_gap: 3, ..Default::default() },
            400,
        );
        let other = branch_seq(20, 50); // history 13: 113
        assert_eq!(0, branch_request(&mut f, &mut s, &other));
        let base = branch_seq(20, 1); // 113 more
        assert_eq!(0, branch_request(&mut f, &mut s, &base));
        let grown = branch_chat(&base[..13], 2, 6); // resumes 13, keeps 19: 345 held
        assert_eq!(13, branch_request(&mut f, &mut s, &grown));
        let third = branch_seq(20, 70);
        assert_eq!(0, branch_request(&mut f, &mut s, &third));
        assert_eq!(1, s.counts.evicted);
        assert!(s.find(&base, &[], &[]).is_none());
        assert_eq!(19, s.entry(s.find(&grown, &[], &[]).unwrap()).at);
        assert_eq!(13, s.entry(s.find(&other, &[], &[]).unwrap()).at);
        assert_eq!(s.entries.len(), f.0.borrow().live);
    }

    /// Upstream: "a reply end supersedes its equal-born history under
    /// pressure: regeneration still equals a fresh pass"
    /// (`prompt_cache_branch_test.zig:77`).
    #[test]
    fn branch_a_reply_end_supersedes_its_equal_born_history_under_pressure() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { warm: Warm::On, min_prompt: 0, min_gap: 3, ..Default::default() },
            400,
        );
        let x = branch_seq(20, 100);
        let z = branch_seq(20, 200);
        assert_eq!(0, branch_request(&mut f, &mut s, &x));
        assert_eq!(0, branch_request(&mut f, &mut s, &z));
        let t1 = branch_seq(20, 1);
        assert_eq!(0, branch_request(&mut f, &mut s, &t1));
        let mut reply = t1.clone();
        reply.extend(branch_seq(6, 500));
        f.pass(&mut s, &reply, &Plan { from: 20, ..Plan::default() });
        assert!(s.keep_born(&reply, 20, 26, std::ptr::null_mut(), &[], &[]));
        assert!(s.find(&x, &[], &[]).is_some());
        let y = branch_seq(20, 300);
        assert_eq!(0, branch_request(&mut f, &mut s, &y));
        assert!(s.find(&z, &[], &[]).is_some());
        assert_eq!(0, branch_request(&mut f, &mut s, &t1));
        let mut edited = t1.clone();
        edited.extend(branch_seq(6, 600));
        edited.extend(branch_seq(5, 700));
        edited.extend(branch_seq(7, 1000));
        assert_eq!(13, branch_request(&mut f, &mut s, &edited));
        assert!(s.held() <= s.budget());
        assert_eq!(s.entries.len(), f.0.borrow().live);
    }

    /// Upstream: "a later turn still supersedes the history and the reply's
    /// end: both go before an older unrelated state"
    /// (`prompt_cache_branch_test.zig:106`).
    #[test]
    fn branch_a_later_turn_supersedes_history_and_reply_end_before_older_state() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { warm: Warm::On, min_prompt: 0, min_gap: 3, ..Default::default() },
            400,
        );
        let x = branch_seq(20, 100);
        assert_eq!(0, branch_request(&mut f, &mut s, &x));
        let t1 = branch_seq(20, 1);
        assert_eq!(0, branch_request(&mut f, &mut s, &t1));
        let mut reply = t1.clone();
        reply.extend(branch_seq(6, 500));
        f.pass(&mut s, &reply, &Plan { from: 20, ..Plan::default() });
        assert!(s.keep_born(&reply, 20, 26, std::ptr::null_mut(), &[], &[]));
        let mut t2 = reply.clone();
        t2.extend(branch_seq(5, 700));
        t2.extend(branch_seq(7, 1000));
        assert_eq!(26, branch_request(&mut f, &mut s, &t2));
        assert!(s.find(&t1, &[], &[]).is_none());
        let w = branch_seq(20, 300);
        assert_eq!(0, branch_request(&mut f, &mut s, &w));
        assert!(s.entries.iter().all(|e| e.at != 26));
        assert!(s.find(&x, &[], &[]).is_some());
        assert!(s.held() <= s.budget());
        assert_eq!(s.entries.len(), f.0.borrow().live);
    }

    /// Upstream: "a warm pass frees its equal-born redundant history before
    /// another conversation's newest" (`prompt_cache_branch_test.zig:132`).
    #[test]
    fn branch_warm_pass_frees_equal_born_redundant_history_before_another_newest() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules {
                lookahead: 1,
                warm: Warm::Waits,
                min_prompt: 0,
                min_gap: 3,
                ..Default::default()
            },
            470,
        );
        let x = branch_seq(20, 100);
        assert_eq!(0, branch_request(&mut f, &mut s, &x));
        let t1 = branch_seq(20, 1);
        assert_eq!(0, branch_request(&mut f, &mut s, &t1));
        let mut reply = t1.clone();
        reply.extend(branch_seq(6, 500));
        f.pass(&mut s, &reply[..25], &Plan { from: 20, ..Plan::default() });
        assert!(s.keep_born(&reply, 20, 25, std::ptr::null_mut(), &[], &[]));
        let mut warm = reply.clone();
        warm.extend(branch_seq(3, 900));
        let l = s.lookup_user(&warm, 20, warm.len() as u32, 0, 0, &[], &[], &[]);
        let id = l.entry.expect("the reply's end");
        assert_eq!(25, s.entry(id).at);
        assert_eq!(l.marks, [28]);
        assert!(s.find(&x, &[], &[]).is_some());
        assert!(s.find(&t1, &[], &[]).is_none());
        assert_eq!(s.entries.len(), f.0.borrow().live);
    }

    /// Upstream: "a turn's rewind state is not superseded by the history
    /// state its own prompt kept: an edit still resumes it"
    /// (`prompt_cache_branch_test.zig:157`).
    #[test]
    fn branch_turns_rewind_state_is_not_superseded_by_its_own_history_state() {
        let mut f = Fake::default();
        let mut s = Store::new(
            f.clone(),
            Rules { min_prompt: 0, min_gap: 3, ..Default::default() },
            400,
        );
        let other = branch_seq(20, 50);
        assert_eq!(0, branch_request(&mut f, &mut s, &other));
        let first = branch_seq(10, 1);
        let p = s.begin_rewind(&first, 8, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(p.marks, [4, 8]);
        assert_eq!(fresh(&first), f.pass(&mut s, &first, &p));
        let third = branch_seq(20, 70);
        assert_eq!(0, branch_request(&mut f, &mut s, &third));
        assert_eq!(1, s.counts.evicted);
        assert!(s.find(&other, &[], &[]).is_none());
        let edited = [1u32, 2, 3, 4, 50, 6, 7, 8, 9, 10];
        let p = s.begin_rewind(&edited, 8, 4, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(4, p.from);
        assert_eq!(fresh(&edited), f.pass(&mut s, &edited, &p));
        assert_eq!(s.entries.len(), f.0.borrow().live);
    }

    // ------------------------------------------------------------------
    // Tail and repeat store walks (prompt_cache_tail_test.zig,
    // prompt_cache_repeat_test.zig)

    /// Upstream: "tail cache: a raw prompt keeps its last chunk start, and
    /// its repeat and a longer prompt resume there"
    /// (`prompt_cache_tail_test.zig:5`).
    #[test]
    fn tail_cache_raw_prompt_keeps_its_last_chunk_start_and_resumes_there() {
        let mut f = Fake::default();
        let mut store = Store::new(
            f.clone(),
            Rules {
                planned: true,
                grid: 4,
                tail: true,
                min_prompt: 0,
                min_gap: 2,
                lookahead: 1,
                ..Default::default()
            },
            1024,
        );
        let prompt: Vec<u32> = (1..=14u32).collect();
        let raw = &prompt[..10];
        let first = store.begin(raw, 0, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(first.marks, [8]);
        let want = f.pass(&mut store, raw, &first);
        let again = store.begin(raw, 0, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(8, again.from);
        assert_eq!(0, again.marks.len());
        assert_eq!(want, f.pass(&mut store, raw, &again));
        let longer = store.begin(&prompt, 0, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(8, longer.from);
        assert_eq!(longer.marks, [12]);
        // A chat names its history: that mark alone, where a tail would also keep the chunk start past it
        assert_eq!(store.marks(&prompt, 0, 9, &[], &[], &[]), [8]);
        assert_eq!(store.marks(&prompt[..3], 0, 0, &[], &[], &[]).len(), 0);
        store.rules_mut().tail = false;
        assert_eq!(store.marks(raw, 0, 0, &[], &[], &[]).len(), 0);
    }

    /// Upstream: "repeat cache: first computes, second keeps, third resumes
    /// with identical state" (`prompt_cache_repeat_test.zig:5`).
    #[test]
    fn repeat_cache_first_computes_second_keeps_third_resumes_with_identical_state() {
        let mut f = Fake::default();
        let mut store = Store::new(
            f.clone(),
            Rules { repeat_min: 16, min_prompt: 0, lookahead: 1, ..Default::default() },
            1024,
        );
        let prompt: Vec<u32> = (1..=20u32).collect();
        let first = store.begin(&prompt, 0, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(0, first.marks.len());
        let want = f.pass(&mut store, &prompt, &first);
        store.note_repeat(&prompt);
        let second = store.begin(&prompt, 0, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(second.marks, [19]);
        assert_eq!(want, f.pass(&mut store, &prompt, &second));
        let third = store.begin(&prompt, 0, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(19, third.from);
        assert_eq!(want, f.pass(&mut store, &prompt, &third));
        let mut changed = prompt.clone();
        changed[19] += 1;
        let miss = store.begin(&changed, 0, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(0, miss.from);
        store.rules_mut().repeat_min = 0;
        assert_eq!(store.marks(&prompt, 0, 0, &[], &[], &[]).len(), 0);
        store.rules_mut().repeat_min = 16;
        store.budget = 1;
        assert_eq!(store.lookup(&prompt, 0, &[], &[], &[]).marks.len(), 0);
        assert_eq!(store.marks(&prompt, 0, 12, &[], &[], &[]), [12]);
    }

    // ------------------------------------------------------------------
    // Learned single-rank walks from prompt_cache_learn_test.zig (the first
    // two walks are already mirrored above as prompt_cache_test.zig:290/320;
    // the paired peer walks live in prompt_learn_peer_walks.rs)

    use std::sync::atomic::{AtomicU64, Ordering};

    static LEARN_FLOOR_SPACE: AtomicU64 = AtomicU64::new(0);
    static LEARN_FLOOR_TICK: AtomicU64 = AtomicU64::new(100);
    static LEARN_INDEX_SPACE: AtomicU64 = AtomicU64::new(485);

    fn learn_floor_free(_: &str) -> Option<u64> {
        Some(LEARN_FLOOR_SPACE.load(Ordering::Relaxed))
    }
    fn learn_floor_clock() -> Option<u64> {
        Some(LEARN_FLOOR_TICK.load(Ordering::Relaxed))
    }
    fn learn_index_free(_: &str) -> Option<u64> {
        Some(LEARN_INDEX_SPACE.load(Ordering::Relaxed))
    }
    fn learn_index_clock() -> Option<u64> {
        Some(100)
    }

    fn learn_scratch(tag: &str) -> String {
        let path = std::env::temp_dir().join(format!("tf-learn-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        path.to_str().unwrap().to_string()
    }

    /// Upstream: "learned states are prompt arithmetic: a request that
    /// decodes rows below one prefills instead, and a decoded state is never
    /// learned" (`prompt_cache_learn_test.zig:88`).
    #[test]
    fn learn_learned_states_are_prompt_arithmetic_and_decoded_states_are_never_learned() {
        use crate::prompt_imprint::{key_of, Imprint};
        let root = learn_scratch("spans");
        let rules = Rules { lookahead: 1, min_prompt: 0, min_gap: 1, ..Default::default() };
        let harness = [7u32; 6];
        let mut im = Imprint::open(&root, 3, 1 << 30).unwrap();
        im.admission.floor = 1 << 20;
        {
            let mut f = Fake::default().learned();
            let mut s = Store::new(f.clone(), rules, 1 << 20).with_imprint(im);
            let mut first = harness.to_vec();
            first.extend_from_slice(&[1, 2, 9]);
            let p = s.begin(&first, 8, &[5], &[], std::ptr::null_mut(), &[]);
            f.pass(&mut s, &first, &p);
            assert!(s.imprint().unwrap().has(key_of(&harness)));
            let im = s.imprint().unwrap();
            assert!(im.has(key_of(&harness)));
        }
        let mut second = harness.to_vec();
        second.extend_from_slice(&[3, 4, 9]);
        for (spans, from) in [
            (vec![[2u32, 4]], 0u32),
            (vec![[6u32, 8]], 5u32),
        ] {
            let mut f = Fake::default().learned();
            let im = Imprint::open(&root, 3, 1 << 30).unwrap();
            let mut s = Store::new(f.clone(), rules, 1 << 20).with_imprint(im);
            let p = s.begin(&second, 8, &[5], &[], std::ptr::null_mut(), &spans);
            assert_eq!(from, p.from);
            let _ = &mut f;
        }
        let other = [8u32, 8, 8, 8, 8, 8, 1, 9];
        let f = Fake::default().learned();
        let im = Imprint::open(&root, 3, 1 << 30).unwrap();
        let mut s = Store::new(f.clone(), rules, 1 << 20).with_imprint(im);
        let span = [1u32, 3];
        let p = s.begin(&other, 7, &[5], &[], std::ptr::null_mut(), &[span]);
        assert_eq!(0, p.from);
        f.0.borrow_mut().at = 5;
        assert!(s.keep(&other, 5, std::ptr::null_mut(), &[], &[span]));
        assert!(!s.imprint().unwrap().has(key_of(&other[..6])));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: "Store learning preserves the disk floor, backs off writes
    /// across keys, and recovers without retained failures"
    /// (`prompt_cache_learn_test.zig:131`).
    #[test]
    fn learn_store_preserves_disk_floor_backs_off_across_keys_and_recovers() {
        use crate::learned_disk::Admission;
        use crate::prompt_imprint::Imprint;
        LEARN_FLOOR_SPACE.store(0, Ordering::Relaxed);
        LEARN_FLOOR_TICK.store(100, Ordering::Relaxed);
        let root = learn_scratch("backoff");
        let mut im = Imprint::open(&root, 11, 1 << 20).unwrap();
        im.admission = Admission::with_readers(learn_floor_free, learn_floor_clock);
        im.admission.floor = 100;
        let mut fake = Fake::default().learned();
        let mut store = Store::new(
            fake.clone(),
            Rules { lookahead: 1, min_prompt: 0, min_gap: 1, ..Default::default() },
            1 << 20,
        )
        .with_imprint(im);
        for i in 0..6u32 {
            let token = i + 1;
            let prompt = [token, token, token, token, token, token, 9, 10];
            if i == 2 {
                LEARN_FLOOR_SPACE.store(10000, Ordering::Relaxed);
                fake.0.borrow_mut().fail_write = true;
            }
            if i == 5 {
                LEARN_FLOOR_TICK.fetch_add(100, Ordering::Relaxed);
                fake.0.borrow_mut().fail_write = false;
            }
            let plan = store.begin(&prompt, 7, &[5], &[], std::ptr::null_mut(), &[]);
            assert_eq!(fresh(&prompt), fake.pass(&mut store, &prompt, &plan));
            let want = if i < 2 { 0 } else if i < 5 { 1 } else { 2 };
            assert_eq!(want, fake.0.borrow().writes);
        }
        assert_eq!(1, store.imprint().unwrap().metas.len());
        assert_eq!(0, store.imprint().unwrap().admission.reserved);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: "learning reserves the existing index rewrite above the
    /// disk floor and resumes an unchanged kept key"
    /// (`prompt_cache_learn_test.zig:174`).
    #[test]
    fn learn_learning_reserves_index_rewrite_above_disk_floor() {
        use crate::learned_disk::Admission;
        use crate::prompt_imprint::{key_of, Imprint};
        LEARN_INDEX_SPACE.store(485, Ordering::Relaxed);
        let root = learn_scratch("index-floor");
        let mut im = Imprint::open(&root, 12, 1 << 20).unwrap();
        im.add(key_of(&[1, 2]), 1, &[1, 2], &[], 1).unwrap();
        im.admission = Admission::with_readers(learn_index_free, learn_index_clock);
        im.admission.floor = 100;
        let scratch = im.index_scratch_bytes().unwrap();
        let mut fake = Fake::default().learned();
        let mut store = Store::new(
            fake.clone(),
            Rules { lookahead: 1, min_prompt: 0, min_gap: 1, ..Default::default() },
            1 << 20,
        )
        .with_imprint(im);
        let prompt = [7u32, 7, 7, 7, 7, 7, 9, 10];
        let plan = store.begin(&prompt, 7, &[5], &[], std::ptr::null_mut(), &[]);
        fake.pass(&mut store, &prompt, &plan);
        assert_eq!(0, fake.0.borrow().writes);
        LEARN_INDEX_SPACE.fetch_add(scratch, Ordering::Relaxed);
        fake.0.borrow_mut().at = 5;
        assert!(store.keep(&prompt, 5, std::ptr::null_mut(), &[], &[]));
        assert_eq!(1, fake.0.borrow().writes);
        assert_eq!(0, store.imprint().unwrap().admission.reserved);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Upstream: "a refused learned state ends the retry: the pass from the
    /// start, one failure, no recall loop"
    /// (`prompt_cache_learn_test.zig:299`).
    #[test]
    fn learn_refused_learned_state_ends_the_retry() {
        use crate::prompt_imprint::{key_of, Imprint};
        let root = learn_scratch("refuse");
        let rules = Rules { lookahead: 1, min_prompt: 0, min_gap: 1, ..Default::default() };
        let harness = [7u32; 6];
        let key = key_of(&harness);
        {
            let mut im = Imprint::open(&root, 3, 1 << 30).unwrap();
            im.admission.floor = 1 << 20;
            let mut f = Fake::default().learned();
            let mut s = Store::new(f.clone(), rules, 1 << 20).with_imprint(im);
            let mut first = harness.to_vec();
            first.extend_from_slice(&[1, 2, 9]);
            let p = s.begin(&first, 8, &[5], &[], std::ptr::null_mut(), &[]);
            assert_eq!(fresh(&first), f.pass(&mut s, &first, &p));
            assert!(s.imprint().unwrap().has(key));
        }
        let mut again = Imprint::open(&root, 3, 1 << 30).unwrap();
        again.admission.floor = 1 << 20;
        let mut f = Fake::default().learned();
        f.0.borrow_mut().at = 5;
        f.0.borrow_mut().refuse_at = Some(5);
        let mut s = Store::new(f.clone(), rules, 1 << 20).with_imprint(again);
        let mut second = harness.to_vec();
        second.extend_from_slice(&[3, 4, 9]);
        let p = s.begin(&second, 8, &[5], &[], std::ptr::null_mut(), &[]);
        assert_eq!(0, p.from);
        assert_eq!(1, s.counts.failed);
        assert_eq!(0, s.entries.len());
        assert_eq!(fresh(&second), f.pass(&mut s, &second, &p));
        let _ = std::fs::remove_dir_all(&root);
    }
}
