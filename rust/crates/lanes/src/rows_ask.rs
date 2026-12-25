//! Questions about kept states (`/v1/imprint`, `/v1/prompt_cache/flush`),
//! answered on the engine thread.
//!
//! Port of `zig/src/core/rows_ask.zig` (260 lines): the ask record, the
//! engine-thread answer (where/load/forget/flush), the shared-store answer,
//! withdraw/wait and the flush helpers; the host's ask queue follows the
//! host wiring.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use tensorfold_core::prompt_radix as radix;
use tensorfold_core::session_store;

use crate::cache_modes::Span;
use crate::prompt_cache::{Entry, Snapshots, Store};
use crate::rows_io;
use crate::rows_read::{self, Resume, ResumeFrom};
use crate::rows_store::Rows;

/// A flush's claim: the engine thread takes a queued one, or its caller
/// withdraws it first and it never runs.
///
/// Upstream: `rows_ask.zig:27  pub const Claim`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Claim {
    Queued,
    Taken,
    Withdrawn,
}

const CLAIM_QUEUED: u8 = 0;
const CLAIM_TAKEN: u8 = 1;
const CLAIM_WITHDRAWN: u8 = 2;

fn claim_of(v: u8) -> Claim {
    match v {
        CLAIM_TAKEN => Claim::Taken,
        CLAIM_WITHDRAWN => Claim::Withdrawn,
        _ => Claim::Queued,
    }
}

/// One question's operation.
///
/// Upstream: `rows_ask.zig:8  pub const Op`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Op {
    #[default]
    Where,
    Load,
    Forget,
    Flush,
    ScopeOpen,
    ScopeDrop,
    ExportState,
    ImportState,
}

impl Op {
    /// Whether the operation belongs to a handover scope.
    ///
    /// Upstream: `rows_ask.zig:20  pub fn handover`.
    pub fn handover(&self) -> bool {
        matches!(
            self,
            Op::ScopeOpen | Op::ScopeDrop | Op::ExportState | Op::ImportState
        )
    }
}

/// Which of a request's keys the host's cache lookups pass.
///
/// Upstream: `rows_ask.zig:25  pub const Keys`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Keys {
    pub starts: bool,
    pub spans: bool,
}

impl Default for Keys {
    fn default() -> Keys {
        Keys {
            starts: true,
            spans: true,
        }
    }
}

/// One question: a rendered conversation (its tokens, chunk starts and
/// decoded spans), and the answer once `done`.
///
/// Upstream: `rows_ask.zig:30  pub const Ask` (its slices are owned storage
/// here; the host side shares the ask by `Arc`).
pub struct Ask {
    pub op: Op,
    pub retain: u32,
    pub prompt: Vec<u32>,
    pub starts: Vec<u32>,
    pub spans: Vec<Span>,
    pub out: Resume,
    /// load: the tokens a disk read brought into RAM (0: none was needed, or
    /// it did not pay).
    pub loaded: u32,
    pub load_seconds: f64,
    /// forget, flush: bytes removed from disk.
    pub freed: u64,
    /// flush: states dropped from RAM.
    pub dropped: u32,
    /// flush: the bytes those states held in the cache's budget.
    pub ram_freed: u64,
    /// the engine keeps conversation states on disk.
    pub disk: bool,
    pub claim: AtomicU8,
    pub scope: u64,
    pub id_hex: String,
    pub token_sha256: String,
    pub model: String,
    pub now_ms: i64,
    pub expires_ms: i64,
    /// export: the state's tokens; import: the tokens loaded.
    pub at: u32,
    /// export: the bundle's build identity.
    pub identity: u64,
    /// import: the file a corrupt bundle failed on.
    pub detail: [u8; 128],
    /// import: the bundle was found and the token is its own, so a failure
    /// keeps the id.
    pub proven: bool,
    /// None only when the engine did what was asked.
    pub failed: Option<String>,
    pub done: AtomicBool,
}

impl Ask {
    /// A queued ask of `op`, its failure the unanswered default.
    pub fn new(op: Op) -> Ask {
        Ask {
            op,
            retain: 0,
            prompt: Vec::new(),
            starts: Vec::new(),
            spans: Vec::new(),
            out: Resume::default(),
            loaded: 0,
            load_seconds: 0.0,
            freed: 0,
            dropped: 0,
            ram_freed: 0,
            disk: false,
            claim: AtomicU8::new(CLAIM_QUEUED),
            scope: 0,
            id_hex: String::new(),
            token_sha256: String::new(),
            model: String::new(),
            now_ms: 0,
            expires_ms: 0,
            at: 0,
            identity: 0,
            detail: [0; 128],
            proven: false,
            failed: Some("HandoverUnanswered".to_string()),
            done: AtomicBool::new(false),
        }
    }

    /// The flush claim.
    pub fn claim_state(&self) -> Claim {
        claim_of(self.claim.load(Ordering::Acquire))
    }

    /// The engine thread's answer from its kept states (None: it keeps none),
    /// keyed as its lookups are.
    ///
    /// Upstream: `rows_ask.zig:56  pub fn answer`.
    pub fn answer<F: Snapshots>(
        &mut self,
        store: Option<&mut Store<F>>,
        keys: Keys,
    ) {
        if self.op == Op::Flush
            && self
                .claim
                .compare_exchange(
                    CLAIM_QUEUED,
                    CLAIM_TAKEN,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
        {
            return; // withdrawn
        }
        self.answer_inner(store, keys);
        self.done.store(true, Ordering::Release);
    }

    /// The answer from no store (the engine stopping): done, and an ask
    /// without a handover answer keeps its unanswered failure.
    ///
    /// Upstream: `rows_ask.zig:56  pub fn answer` with a null store.
    pub fn answer_none(&mut self) {
        if self.op == Op::Flush
            && self
                .claim
                .compare_exchange(
                    CLAIM_QUEUED,
                    CLAIM_TAKEN,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
        {
            return; // withdrawn
        }
        self.done.store(true, Ordering::Release);
    }

    fn answer_inner<F: Snapshots>(
        &mut self,
        store: Option<&mut Store<F>>,
        keys: Keys,
    ) {
        let Some(s) = store else {
            return;
        };
        self.disk = s.disk.is_some();
        let prompt = self.prompt.clone();
        let starts: Vec<u32> = if keys.starts {
            self.starts.clone()
        } else {
            Vec::new()
        };
        let spans: Vec<Span> = if keys.spans {
            self.spans.clone()
        } else {
            Vec::new()
        };
        match self.op {
            Op::ScopeOpen | Op::ScopeDrop | Op::ExportState | Op::ImportState => {
                // a host that answers here has no scope stores: 501
                self.failed = Some("HandoverUnsupported".to_string());
                return;
            }
            Op::Where => {}
            Op::Load => {
                let have = s.find(&prompt, &starts, &spans);
                let t0 = rows_io::now_ns();
                let got = rows_read::recall(
                    s,
                    &prompt,
                    prompt.len() as u32,
                    &starts,
                    &spans,
                    have,
                );
                if let Some(id) = got
                    && Some(id) != have
                {
                    self.loaded = s.entry(id).at;
                    self.load_seconds = (rows_io::now_ns() - t0) as f64 / 1e9;
                }
            }
            Op::Forget => {
                if let Some(r) = s.disk.as_mut() {
                    self.freed = r.forget_all();
                }
            }
            Op::Flush => {
                flush(self, s);
                return;
            }
        }
        self.out = rows_read::resumable(s, &prompt, &starts, &spans);
    }

    /// The answer from TF_KV_SHARE's store over pool pages: no disk; flush
    /// keeps its newest `retain` states.
    ///
    /// Upstream: `rows_ask.zig:91  pub fn answerShared`.
    pub fn answer_shared(&mut self, s: &mut session_store::Store<'_>) -> bool {
        if self.op == Op::Flush && !s.can_flush(self.retain) {
            return false;
        }
        if self.op == Op::Flush
            && self
                .claim
                .compare_exchange(
                    CLAIM_QUEUED,
                    CLAIM_TAKEN,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
        {
            return true;
        }
        if self.op == Op::Flush {
            if let Ok(c) = s.flush(self.retain) {
                self.dropped = c.states as u32;
                self.ram_freed = c.bytes;
            }
            self.done.store(true, Ordering::Release);
            return true;
        }
        let q = radix::Query {
            key: &self.prompt,
            prompt_len: self.prompt.len() as u32,
            starts: &self.starts,
            ..radix::Query::default()
        };
        let ram: u32 = s.find_prompt(&q).map_or(0, |f| f.at);
        self.out = Resume {
            tokens: self.prompt.len() as u32,
            ram,
            disk: 0,
            disk_bytes: 0,
            from: if ram > 0 {
                ResumeFrom::Ram
            } else {
                ResumeFrom::None
            },
            seconds: 0.0,
        };
        self.done.store(true, Ordering::Release);
        true
    }

    /// Sets a handover ask's outcome and marks it done.
    pub fn finish_handover(&mut self, result: Result<(), String>) {
        match result {
            Ok(()) => self.failed = None,
            Err(e) => self.failed = Some(e),
        }
        self.done.store(true, Ordering::Release);
    }

    /// A flush's caller stops waiting: true when the engine had not taken
    /// it, so nothing is dropped and nothing holds.
    ///
    /// Upstream: `rows_ask.zig:112  pub fn withdraw`.
    pub fn withdraw(&self) -> bool {
        self.claim
            .compare_exchange(
                CLAIM_QUEUED,
                CLAIM_WITHDRAWN,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// The answer within `ms` milliseconds (false: none came).
    ///
    /// Upstream: `rows_ask.zig:117  pub fn wait`.
    pub fn wait(&self, ms: u32) -> bool {
        let mut waited: u32 = 0;
        while !self.done.load(Ordering::Acquire) {
            if waited >= ms {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
            waited += 2;
        }
        true
    }
}

/// Whether a disk state or staged write is a kept entry's own: the same
/// position, tokens and decoded spans.
fn own_of(entries: &[Entry], at: u32, tokens: &[u32], spans: &[Span]) -> bool {
    entries.iter().any(|e| {
        !e.expired
            && e.at == at
            && e.tokens == tokens
            && crate::cache_modes::equal(&e.decode_spans, spans, at)
    })
}

fn forget_except<F: Snapshots>(
    r: &mut Rows,
    family: &mut F,
    entries: &[Entry],
) -> u64 {
    let before = r.held();
    if let Some(w) = r.worker.clone() {
        for job in w.cancellations().into_iter().flatten() {
            if !own_of(entries, job.at, &job.tokens, &job.spans) {
                // a dropped entry's staged write must not publish; ones not
                // yet staged went with it
                crate::rows_write::fence(r);
                break;
            }
        }
    }
    let mut i = r.states.len();
    while i > 0 {
        i -= 1;
        let own = {
            let s = &r.states[i];
            own_of(entries, s.at, &s.tokens, &s.spans)
        };
        if !own {
            r.remove(family, i);
        }
    }
    before - r.held()
}

/// Every state except the newest `retain` complete states dropped, with their
/// Rows disk states; the plans reset.
fn flush<F: Snapshots>(a: &mut Ask, s: &mut Store<F>) {
    let (dropped, ram_freed) = s.flush_states_retain(a.retain as usize);
    a.dropped = dropped as u32;
    a.ram_freed = ram_freed;
    if a.retain == 0 {
        if let Some(r) = s.disk.as_mut() {
            a.freed = r.forget_all();
        }
    } else {
        let Store {
            disk,
            family,
            entries,
            ..
        } = s;
        if let Some(r) = disk.as_mut() {
            a.freed = forget_except(r, family, entries);
        }
    }
}


/// A host's side of disk states: the asks waiting for its engine thread, and
/// when the engine last went quiet.
///
/// Upstream: `rows_ask.zig:175  pub const Disk` (the host shares an ask by
/// `Arc<Mutex<Ask>>`; the upstream raw `*Ask` pointer contract becomes the
/// queue handle here, and the optional `shared` TF_KV_SHARE store pointer is
/// wired by the host port that owns its borrowed `Store` -- ADR-084).
#[derive(Default)]
pub struct Disk {
    pub asks: Vec<Queued>,
    /// while one waits unwithdrawn, the host admits nothing new
    pub flushes: Vec<Queued>,
    /// the host's admissions when the writer last looked: a new one restarts
    /// the quiet
    pub seen: u64,
    pub since: Option<i128>,
}

/// A queued ask shared between the host and the engine thread (the port's
/// safe stand-in for upstream's raw `*Ask` kept alive by the host).
#[derive(Clone)]
pub struct Queued(Arc<Mutex<Ask>>);

impl Queued {
    pub fn new(a: Ask) -> Queued {
        Queued(Arc::new(Mutex::new(a)))
    }

    pub fn lock(&self) -> std::sync::MutexGuard<'_, Ask> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn op(&self) -> Op {
        self.lock().op
    }

    pub fn done(&self) -> bool {
        self.lock().done.load(Ordering::Acquire)
    }

    /// A flush's caller stops waiting (the upstream `withdraw` through the
    /// host's shared pointer).
    pub fn withdraw(&self) -> bool {
        self.lock().withdraw()
    }

    /// The answer within `ms` milliseconds (false: none came).
    pub fn wait(&self, ms: u32) -> bool {
        let mut waited: u32 = 0;
        loop {
            if self.done() {
                return true;
            }
            if waited >= ms {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
            waited += 2;
        }
    }
}

impl Disk {
    /// The quiet after the last admission before the first write: a client's
    /// next turn often comes sooner.
    ///
    /// Upstream: `rows_ask.zig:184  pub const quiet_ns`.
    pub const QUIET_NS: i128 = 150 * 1_000_000;

    /// Queue `a` (the host's lock held).
    ///
    /// Upstream: `rows_ask.zig:187  pub fn push`.
    pub fn push(&mut self, a: Queued) -> bool {
        if a.op() == Op::Flush {
            self.flushes.push(a);
        } else {
            self.asks.push(a);
        }
        true
    }

    /// Whether a flush waits for the requests in flight: admissions hold
    /// until it is answered (the host's lock held).
    ///
    /// Upstream: `rows_ask.zig:194  pub fn holding`.
    pub fn holding(&self) -> bool {
        self.flushes
            .iter()
            .any(|a| a.lock().claim_state() == Claim::Queued)
    }

    /// Whether any ask waits, a flush or another (the host's lock held).
    ///
    /// Upstream: `rows_ask.zig:201  pub fn waiting`.
    pub fn waiting(&self) -> bool {
        !self.asks.is_empty() || !self.flushes.is_empty()
    }

    /// The waiting flushes, taken whole once no request is in flight (the
    /// host's lock held).
    ///
    /// Upstream: `rows_ask.zig:206  pub fn takeFlushes`.
    pub fn take_flushes(&mut self) -> Vec<Queued> {
        std::mem::take(&mut self.flushes)
    }

    /// The queued asks, taken (the host's lock held).
    ///
    /// Upstream: `rows_ask.zig:213  pub fn take`.
    pub fn take(&mut self) -> Vec<Queued> {
        std::mem::take(&mut self.asks)
    }

    /// Whether the writer may run now: no admission since `QUIET_NS` ago
    /// (`admissions`: the host's count so far).
    ///
    /// Upstream: `rows_ask.zig:220  pub fn quiet`.
    pub fn quiet(&mut self, admissions: u64, now: i128) -> bool {
        if self.seen != admissions || self.since.is_none() {
            self.seen = admissions;
            self.since = Some(now);
            return false;
        }
        now - self.since.unwrap_or(now) >= Self::QUIET_NS
    }

    /// Asks left when the engine stops, answered as having no states.
    ///
    /// Upstream: `rows_ask.zig:229  pub fn close`.
    pub fn close(&mut self) {
        for a in self.asks.drain(..) {
            a.lock().answer_none();
        }
        for a in self.flushes.drain(..) {
            a.lock().answer_none();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_cache::Rules;
    use crate::prompt_cache_fake::Fake;

    /// Mirrors `rows_ask.zig:245`: a handover ask on a host without scope
    /// stores answers unsupported; one left at a stop stays unanswered.
    #[test]
    fn a_handover_ask_on_a_host_without_scope_stores_answers_unsupported() {
        let fake = Fake::default();
        let mut store = Store::new(fake, Rules::default(), 1000);
        for op in [Op::ScopeOpen, Op::ScopeDrop, Op::ExportState, Op::ImportState] {
            let mut a = Ask::new(op);
            a.answer(Some(&mut store), Keys::default());
            assert!(a.done.load(Ordering::Acquire));
            assert_eq!(a.failed.as_deref(), Some("HandoverUnsupported"));
        }
        let mut left = Ask::new(Op::ImportState);
        let none: Option<&mut Store<Fake>> = None;
        left.answer(none, Keys::default());
        assert!(left.done.load(Ordering::Acquire));
        assert_eq!(left.failed.as_deref(), Some("HandoverUnanswered"));
    }

    /// The port-added walk answers a where ask from a store with no states:
    /// it reports the prompt's length and no RAM/disk resume.
    #[test]
    fn a_where_ask_reports_the_prompt_with_no_states() {
        let fake = Fake::default();
        let mut store = Store::new(fake, Rules::default(), 1000);
        let mut a = Ask::new(Op::Where);
        a.prompt = vec![1, 2, 3];
        a.answer(Some(&mut store), Keys::default());
        assert!(a.done.load(Ordering::Acquire));
        assert_eq!(a.out.tokens, 3);
        assert_eq!(a.out.from, ResumeFrom::None);
        assert!(!a.disk);
        assert!(a.wait(1));
    }
    /// The port-added walk queues a where ask and a flush, checks holding and
    /// waiting, withdraws the flush and takes both lists.
    #[test]
    fn the_host_queue_sorts_asks_and_flushes_and_takes_them() {
        let mut d = Disk::default();
        assert!(!d.waiting() && !d.holding());
        let where_ask = Queued::new(Ask::new(Op::Where));
        let flush = Queued::new(Ask::new(Op::Flush));
        assert!(d.push(where_ask.clone()));
        assert!(d.push(flush.clone()));
        assert!(d.waiting());
        assert!(d.holding());
        assert_eq!(d.asks.len(), 1);
        assert_eq!(d.flushes.len(), 1);
        assert!(flush.withdraw());
        assert!(!flush.withdraw());
        assert!(!d.holding());
        let taken = d.take();
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].op(), Op::Where);
        assert!(d.asks.is_empty() && d.waiting());
        let flushes = d.take_flushes();
        assert_eq!(flushes.len(), 1);
        assert_eq!(flushes[0].op(), Op::Flush);
        assert!(!d.waiting() && !d.holding());
    }

    /// The port-added walk checks the quiet window restarts on an admission
    /// and opens after `QUIET_NS` with no new one.
    #[test]
    fn the_quiet_window_restarts_on_an_admission_and_opens_after_its_wait() {
        let mut d = Disk::default();
        assert!(!d.quiet(1, 0));
        assert!(!d.quiet(1, Disk::QUIET_NS - 1));
        assert!(d.quiet(1, Disk::QUIET_NS));
        assert!(!d.quiet(2, 2 * Disk::QUIET_NS));
        assert!(!d.quiet(2, 3 * Disk::QUIET_NS - 1));
        assert!(d.quiet(2, 3 * Disk::QUIET_NS));
    }

    /// The port-added walk closes the queue: asks are answered as having no
    /// states, flush claims are taken, and a withdrawn flush stays unanswered.
    #[test]
    fn closing_the_queue_answers_every_waiting_ask() {
        let mut d = Disk::default();
        let where_ask = Queued::new(Ask::new(Op::Where));
        let import = Queued::new(Ask::new(Op::ImportState));
        let flush = Queued::new(Ask::new(Op::Flush));
        let withdrawn = Queued::new(Ask::new(Op::Flush));
        assert!(d.push(where_ask.clone()));
        assert!(d.push(import.clone()));
        assert!(d.push(flush.clone()));
        assert!(d.push(withdrawn.clone()));
        assert!(withdrawn.withdraw());
        d.close();
        assert!(!d.waiting() && !d.holding());
        assert!(where_ask.done() && where_ask.wait(1));
        assert_eq!(
            where_ask.lock().failed.as_deref(),
            Some("HandoverUnanswered")
        );
        assert!(import.done());
        assert_eq!(import.lock().failed.as_deref(), Some("HandoverUnanswered"));
        assert!(flush.done());
        assert!(flush.lock().wait(1));
        assert_eq!(flush.lock().claim_state(), Claim::Taken);
        assert!(!withdrawn.done());
        assert_eq!(withdrawn.lock().claim_state(), Claim::Withdrawn);
    }

}
