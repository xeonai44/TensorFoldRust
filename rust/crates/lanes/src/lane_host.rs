//! The lane core served to the HTTP threads: one thread owns the core and steps
//! rounds while any stream lives.
//!
//! Port of `zig/src/core/lane_host.zig`. Requests queue as jobs (foreground
//! before background), the engine thread admits them into the lane core, steps
//! rounds, delivers each stream's tokens as they land, and finishes the job when
//! its stream ends — dropping the request and sink it was given (ADR-016's
//! contract). The prompt-cache hooks (upstream's `cache: ?*pc.Store`, the Job's
//! entry/marks and the keep hook) port with `core/prompt_cache.zig` in Phase 2;
//! upstream runs this host with `cache = null` for backends without reuse, which
//! is every backend the port admits today.

use crate::cache_modes;
use crate::engine::Engine as Core;
use crate::lane_host_fill::Share;
use crate::lane_host_status::StatusState;
use crate::recall;
use crate::recall_store;
use crate::stream::{Image, Reason as StreamReason, Stream};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex};
use tensorfold_engine::{
    Engine, Event, EventSink, Finished, Id, Info, LearnError, LearnEvent, LearnReport,
    LearnRequest, LearnSink, Learner, LearnerStep, Memory, OwnedLesson, QueuedLesson,
    Reason, Request, SinkRef, Stats, Status, SubmitError,
};

/// A family's image frame key (`lane_host.zig:67  frame_key`): the images'
/// frame, 0 for text's.
pub type FrameKey = fn(&[Image<'_>]) -> u32;

/// The host's structured-reply compiler seam: a structured request's
/// `Structure` becomes the stream's `Constraint` on the engine thread, or the
/// host's grammar refusal. See [`crate::lane_host_grammar`] for the portable
/// compilation core and ADR-404 for the `Feature` handoff blocker.
pub type ReplyGrammar = Box<
    dyn Fn(
            &tensorfold_engine::Structure<'_>,
        ) -> Result<crate::grammar::Constraint, crate::lane_host_grammar::ReplyError>
        + Send,
>;

/// Upstream: `min_match` (lane_host.zig:24).
pub(crate) const MIN_MATCH: i64 = 4;

/// A stable process-unique host identity (safe stand-in for upstream's
/// `&LaneHost` pointer recorded in a counted pool).
static NEXT_HOST_TOKEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

/// The backend's driver for a lone greedy stream; None: every stream in
/// the lane core (upstream lane_host.zig:39's `lone` — engine_lone.zig:5's
/// `Lone` with its sampled switch and run hook, re-exported at
/// engine_api.zig:324). The port's driver is a boxed closure over the family's
/// backend, built by the serve path.
/// The lone run's result (upstream's anyerror with the Cancelled flag
/// apart): `Ok(false)` the stream finished, `Ok(true)` handed over, Err
/// the failure.
pub type LoneOutcome = Result<bool, LoneFailure>;

/// The lone driver's run: prefill `s`, then its rounds on the GPU
/// (upstream's `run` fn pointer; the port's closure over the family's
/// backend).
pub type LoneRun =
    Box<dyn FnMut(*mut Stream<'static>, LoneHooks<'_>) -> LoneOutcome + Send>;

pub struct LoneDriver {
    /// it drives sampled streams too (upstream's `sampled`)
    pub sampled: bool,
    /// it drives streams with drafts off too
    pub plain: bool,
    /// it gives each token its logprob row too
    pub logprobs: bool,
    /// it masks each window's rows by the stream's grammar too
    pub structures: bool,
    /// it takes image requests too (false: they stay in the lane core)
    pub images: bool,
    /// thinking budgets above this and loop guards: it hands the stream over
    /// before a forced close (0: never)
    pub min_budget: u32,
    /// it takes the lane core's stream back between rounds (`LoneHooks.resumed`);
    /// else only opens
    pub resumes: bool,
    pub run: LoneRun,
}

/// What a lone driver tells the host between rounds: tokens landed; and
/// asks: hand the stream over now? (upstream engine_api.zig:332
/// LoneHooks — the port's callback objects, no ctx pointer).
pub struct LoneHooks<'h> {
    pub committed: &'h mut dyn FnMut(),
    pub yield_now: &'h mut dyn FnMut() -> bool,
    /// the stream comes from the lane core between rounds: no prompt pass, its
    /// drafts the core's
    pub resumed: bool,
    /// after a completed nonfinal prompt call, true transfers the unfinished
    /// pass to the shared fill queue
    pub prefill_yield: Option<&'h mut dyn FnMut() -> bool>,
}

/// The lone run's failures (upstream's `error.Cancelled` apart from the
/// rest, which finish failed with the words).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoneFailure {
    Cancelled,
    Failed(String),
}

/// A job's Recall: its reader of the record while reading, and the counters
/// its reply's telemetry carries.
///
/// Upstream: `lane_host_recall.zig:8  pub const Slot`.
#[derive(Default)]
pub(crate) struct RecallSlot {
    pub(crate) reader: Option<recall::Reader>,
    reading: bool,
}

/// One admitted or queued request. The job owns the request, the sink, the
/// stream and the proposer for as long as it lives (upstream's Job holds the
/// same four).
pub struct Job {
    pub(crate) id: Id,
    pub(crate) request: Box<Request<'static>>,
    sink: Option<Box<dyn EventSink + Send>>,
    pub(crate) stream: Option<Box<Stream<'static>>>,
    pub(crate) delivered: usize,
    rows_delivered: usize,
    pub(crate) began: Option<std::time::Instant>,
    pub(crate) prefilled: Option<std::time::Instant>,
    /// Tokens the last send landed, for the decode-rate mark.
    decoded_mark: Option<u64>,
    /// The kept state the backend restores, until its prompt pass reports
    /// (lane_host.zig:66).
    pub(crate) entry: Option<u64>,
    /// Where the pass keeps states.
    pub(crate) marks: Vec<u32>,
    /// The furthest mark its prompt pass has stood at, kept or not
    /// (lane_job.zig:45's reached).
    pub(crate) reached: u32,
    /// Its wait for another fill's cut, while queued (`lane_host_prefix.zig:9`).
    pub(crate) prefix: crate::lane_host_prefix::Waiting,
    /// The store's kept count when the job looked it up.
    pub(crate) kept0: u64,
    /// The admission ran: the pass's reports reach the store
    /// (lane_host.zig:62's started).
    pub(crate) started: bool,
    /// a lone driver's prefilled event went out (lane_host.zig:61's
    /// prefill_sent)
    lone_prefill_sent: bool,
    /// Prompt rows already reported, never a count back.
    pub(crate) progress_rows: u32,
    /// Its reads of Recall's record.
    pub(crate) recall: RecallSlot,
    /// Its disk state read ahead while queued (`lane_host_fetch.zig:11`'s
    /// Ticket, lane_job.zig:50).
    pub(crate) fetch: crate::lane_host_fetch::Ticket,
    /// Slow-reader hold state (upstream `lane_host_backlog.zig:14`'s Watch).
    pub(crate) backlog: crate::lane_host_backlog::Watch,
    /// The job's KV ledger lease, promised when it leaves the queue and
    /// returned when it ends (`lane_host_ledger.zig`).
    pub(crate) lease: tensorfold_core::kv_ledger::Lease,
    /// Its first prompt chunk ran (`lane_job.zig:24  fill_began`).
    pub(crate) fill_began: bool,
    /// Chunk choices it has waited since admission or its last chunk (`lane_job.zig:27`).
    pub(crate) fill_wait: usize,
    /// The engine thread says the prompt pass is going: status/ledger readers
    /// may count this job's fill atomics (`lane_job.zig:31  fill_on`).
    pub(crate) fill_on: AtomicBool,
    /// This attempt's prompt pass in the load ledger (`lane_job.zig:34  load`).
    pub(crate) load: crate::lane_host_load::Pass,
    /// Its saved prefix's restore fallback is counted, once a request (`lane_job.zig:66`).
    pub(crate) fell_back: bool,
    /// While queued: the hold its last admission attempt met (`lane_job.zig:64`).
    pub(crate) wait_reason: tensorfold_core::wait_reason::Wait,
    /// When it was submitted, on the host's clock (`lane_job.zig:15  submitted`).
    pub(crate) submitted: i128,
    /// First admission's time, retained if a background pass later yields
    /// (`lane_job.zig:16  admitted_ns`).
    pub(crate) admitted_ns: Option<i128>,
    /// Decode time its prompt has lent replies (`lane_job.zig:18  fill_lent_ns`).
    pub(crate) fill_lent_ns: f64,
    /// Its admission's number (`lane_job.zig:42  seq`).
    pub(crate) seq: u64,
    /// The admissions count when it first waited at the head for pool room
    /// (`lane_job.zig:43  waits_since`).
    pub(crate) waits_since: Option<u64>,
    /// A filling job's kept state serial, given back until its first call borrows
    /// it again (`lane_job.zig:32  lent`).
    pub(crate) lent: Option<u64>,
    /// Net room for this pass, until kept or ended (`lane_job.zig:33  cache_promise`).
    pub(crate) cache_promise: crate::prompt_cache_reserve::Room,
    /// Monotonic prompt-cache request generation shared across this job's marks
    /// (`lane_job.zig:40  request_gen`).
    pub(crate) request_gen: u64,
    /// Exact family frame, before its compact cache-word hash (`lane_job.zig:37  frame`).
    pub(crate) frame: u32,
    /// The request's cache key with its image frame in the first word
    /// (`lane_job.zig:38  key`); empty: its own.
    pub(crate) key: Vec<u32>,
    /// Folded Memory Weights v3 transient snapshot as `(address, at)` (the
    /// controller's `SnapHandle`, kept `Send` for the job Arc), freed on job
    /// finish (`lane_job.zig:55  memory_snap`).
    pub(crate) memory_snap: Option<(usize, u32)>,
    /// `[M virtual prefix zeros ++ stripped user prompt]` (`lane_job.zig:56`).
    pub(crate) memory_prompt: Vec<u32>,
    /// Its memory prefix could not be restored: it runs its own prompt instead
    /// (`lane_job.zig:57  memory_refused`).
    pub(crate) memory_refused: bool,
    /// The published memory version its routing saw, which its reply reports
    /// (`lane_job.zig:59  memory_version`).
    pub(crate) memory_version: Option<u64>,
    /// #2349: its handover scope's store slot index, held while it runs
    /// (`lane_job.zig:39  scoped`).
    pub(crate) scoped: Option<usize>,
    /// #2349: its handed-over state failed to restore; nothing of a fresh
    /// prefill goes out (`lane_job.zig:40  handover_refused`).
    pub(crate) handover_refused: bool,
    /// Its lookup's resume reason; `bypass` until one runs
    /// (`lane_job.zig:59  why`).
    pub(crate) why: crate::why::Why,
}

pub(crate) struct Shared {
    pub(crate) queued: Vec<Arc<Mutex<Job>>>,
    pub(crate) admitted: Vec<Arc<Mutex<Job>>>,
    /// Admitted jobs whose prompt is still filling (upstream `lane_host.zig:46`).
    pub(crate) filling: Vec<Arc<Mutex<Job>>>,
    pub(crate) cancels: Vec<Id>,
    pub(crate) closing: bool,
    /// The Mac app's questions about kept states, and the disk writer's quiet
    /// (upstream `lane_host.zig:78  disk`).
    pub(crate) disk: crate::rows_ask::Disk,
    /// Jobs admitted so far: each admission's sequence
    /// (upstream `lane_host.zig:75  admissions`).
    pub(crate) admissions: u64,
}

/// Upstream: `lane_host.zig:99  pub const ThreadInit`.
pub type ThreadInit = Box<dyn FnOnce() -> Result<(), String> + Send>;

/// Upstream: lane_host.zig:19  pub const LaneHost.
pub struct LaneHost {
    shared: Arc<(Mutex<Shared>, Condvar)>,
    pub(crate) core: Mutex<Core<'static>>,
    pub(crate) info: Info,
    /// Stable identity a counted pool records (`Pool.host`).
    pub(crate) host_token: usize,
    /// The published status counts (the port's mutex, ADR-076).
    st: StatusState,
    /// Kept prompt states (engine thread only; upstream's `cache` at
    /// lane_host.zig:41 — the port's shared handle for the hook's
    /// re-entry, the lock uncontended on the one thread).
    pub(crate) cache: Option<Arc<Mutex<Box<dyn crate::prompt_cache::CacheStore>>>>,
    /// Device memory read (upstream's `memoryFn`, lane_host.zig:217):
    /// None when the backend keeps no count.
    memory_fn: Option<Arc<dyn Fn(bool) -> Option<Memory> + Send + Sync>>,
    /// The family's queue as a keepalive target (upstream's
    /// `keepalive_target` slot, lane_host.zig:116 — set by the native
    /// Metal hosts; the tick closure the server's idle ticker runs).
    keepalive_target: Option<Arc<dyn Fn() + Send + Sync>>,
    /// The family's Sliding Weights learner; None: learn requests are
    /// refused (upstream lane_host.zig:44's `learner` — the port's
    /// Mutex keeps the Sync host; the engine thread is its only taker,
    /// the lock uncontended as the cache's is).
    pub(crate) learner: Mutex<Option<Box<dyn Learner + Send>>>,
    /// The backend's lone-stream driver (upstream lane_host.zig:39's
    /// `lone` — the engine thread its only runner).
    lone: Mutex<Option<LoneDriver>>,
    /// learn requests waiting for an idle engine (upstream
    /// lane_host.zig:45's `lessons`).
    pub(crate) lessons: Mutex<Vec<QueuedLesson>>,
    /// The recall record later requests draft from and add to (upstream's
    /// `recall`, lane_host.zig:42 -- shared with the server).
    recall: Mutex<Option<Arc<Mutex<recall_store::Store>>>>,
    /// the open lesson's sink, from its begin through its done (the
    /// adapter stores it upstream; the host owns it here)
    open_sink: Mutex<Option<SinkRef>>,
    /// the learner holds a begun job (engine thread only; upstream
    /// lane_host.zig:46's `lesson_open` — an atomic so the host stays
    /// Sync for the Arc`<dyn Engine>`)
    pub(crate) lesson_open: std::sync::atomic::AtomicBool,
    /// The learner's last step: a put-back has not reached the device, so
    /// replies are refused and audits answer Busy (upstream
    /// lane_host.zig:49's `stale`).
    pub(crate) stale: std::sync::atomic::AtomicBool,
    /// The exact page tier below the prompt radix store (upstream
    /// lane_host.zig:60's `page_disk: ?*Tier` — the port's engine-thread seam).
    page_disk: Option<crate::lane_host_fetch::PageDiskSlot>,
    /// Slow-reader limits and counters (upstream `unread_limits`).
    pub(crate) unread_limits: crate::lane_host_backlog::Limits,
    /// OS memory pressure (upstream `pressure: ?Governor`), behind a mutex
    /// for the engine thread's polls and the submit path's refusal.
    pub(crate) pressure: Mutex<Option<tensorfold_core::memory_pressure::Governor>>,
    /// Owned work scopes for a backend's watchdog; None: off.
    pub(crate) activity: Option<crate::lane_activity::Activity>,
    /// Restore before admission, release at idle.
    pub(crate) weight_release: Option<crate::lane_activity::WeightRelease>,
    /// The backend's error observer (`lane_activity::Failure`).
    failure: Option<crate::lane_activity::Failure>,
    /// Backend readiness (upstream `h.health: ?api.HealthSource`): None is
    /// healthy; a false reading refuses submissions with `Closed`. Upstream's
    /// raw ctx/read/reason/stop source is a safe closure here (the Rust
    /// `Status` contract has no health fields).
    health: Option<Box<dyn Fn() -> bool + Send + Sync>>,
    /// The KV ledger (upstream `kv: ?kv.Ledger` + Info.ledger's price).
    pub(crate) kv: Mutex<Option<crate::lane_host_ledger::ByteLedger>>,
    /// The engine thread, joined by `stop` (upstream joins its thread there).
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Runs first on the engine thread: binds a per-thread backend such as
    /// CUDA (upstream `lane_host.zig:81  on_thread`). A failure closes the
    /// host and ends every queued job (`lane_thread.zig:3`).
    pub(crate) on_thread: Mutex<Option<ThreadInit>>,
    /// `--myelin`: live self-evolving Metal 4 runtime and /myelin API; None:
    /// off (upstream `lane_host.zig:98  myelin`).
    pub(crate) myelin: Mutex<Option<Box<dyn tensorfold_core::myelin_api::MyelinHook + Send>>>,
    /// Decisions' label scores waiting for the engine thread (upstream
    /// lane_host_score.zig's Queue).
    pub(crate) scores: Mutex<crate::lane_host_score::Queue>,
    /// The host is closing (upstream's atomic closing flag): new score asks
    /// fail and queued ones are answered without running.
    pub(crate) closing: std::sync::atomic::AtomicBool,
    /// `halt`'s reason: what is left finishes failed with it (None: a stop
    /// cancels what is left). Upstream: `lane_host.zig:51`.
    pub(crate) halt_reason: Mutex<Option<String>>,
    /// A request's wait for a cut another prompt is filling
    /// (upstream `lane_host.zig:87  prefix`).
    pub(crate) prefix: Mutex<crate::lane_host_prefix::Wait>,
    /// The backend prefills `Request.decode_spans` with decoded rows'
    /// arithmetic, cache or not (upstream `lane_host.zig:64  decoded_rows`).
    decoded_rows: std::sync::atomic::AtomicBool,
    /// This host's part of the load ledger (`lane_host.zig:94  load`).
    pub(crate) load: crate::lane_host_load::State,
    /// How the engine holds KV, set before start; None: no capacity group
    /// (`lane_host.zig:95  capacity`).
    pub(crate) capacity: Mutex<Option<crate::lane_host_load::Source>>,
    /// Prompt work's share of wall time beside decoding streams
    /// (`lane_host.zig:84  share`).
    pub(crate) share: Mutex<Share>,
    /// TENSORFOLD_PREFILL_ORDER=srpt: less work left goes first
    /// (`lane_host.zig:86  srpt`).
    pub(crate) srpt: Mutex<crate::lane_host_srpt::Srpt>,
    /// Background requests older than this may precede foreground work
    /// (`lane_host.zig:91  priority_age_ns`; 0: FIFO).
    priority_age_ns: AtomicI64,
    /// The family's admission pool fit predicate (upstream `Info.admit`).
    pub(crate) admit: Mutex<Option<Arc<dyn crate::lane_host_admit::Admit>>>,
    /// Lanes the backend had memory for at its last `LaneMemory`, until a job
    /// ends (`lane_host.zig:76  memory_lanes`); -1: not limited.
    memory_lanes: AtomicI64,
    /// Nanoseconds a warm pass waits for other work before its first chunk
    /// (`lane_host.zig:80  warm_quiet`).
    warm_quiet_ns: AtomicU64,
    /// --decode-share given by flag (the env never opts in): a chunk-invariant
    /// family may cap (`lane_host.zig:85  decode_cap`).
    decode_cap: AtomicBool,
    /// The backend's last known `reports_fill` (read without waiting on the
    /// core lock: ledger publication may run on a submitting thread while the
    /// engine thread is inside a synchronous prompt pass).
    reports_fill_cache: AtomicBool,
    /// The backend's last known `chunk_invariant` (read the same way, so a
    /// prompt hook running under the core lock sees the family's declaration).
    chunk_invariant_cache: AtomicBool,
    /// The core's last known runnable-stream count (so a prompt hook running
    /// under the core lock can read the scheduler's predicate).
    runnable_cache: AtomicU64,
    /// Folded Memory Weights v3 controller (`lane_host.zig:71  folded_memory`),
    /// set before start; None: memory ops report not attached.
    pub(crate) folded_memory: Mutex<Option<Box<dyn tensorfold_core::memory_api::MemoryController + Send>>>,
    /// Memory ops waiting for the engine thread (`lane_host.zig:72  mem_ops`).
    pub(crate) mem_ops: crate::lane_host_memory::Queue,
    /// Whether the host started with a folded-memory controller: upstream
    /// picks its engine loop at start, compiling memory polling out when none
    /// was attached (`lane_host_run.zig:22`).
    memory_loop: AtomicBool,
    /// Opt-in family round planner (`lane_host.zig:82  rounds`: prompt pieces,
    /// decode rows in one pass; None: whole or chunked prompts). Boxed behind
    /// the host's lock so `finish` can tell the planner when a job left
    /// (`lane_rounds.zig:51  left`).
    pub(crate) rounds: Mutex<Option<Box<dyn crate::lane_rounds::Planner + Send>>>,
    /// This round's prompt pieces (`lane_host.zig:109  pieces`).
    pub(crate) pieces: Mutex<Vec<crate::lane_rounds::Piece>>,
    /// This round's prompts whose rows are in (`lane_host.zig:110  finals`).
    pub(crate) finals: Mutex<Vec<usize>>,
    /// A family's own copy-proposer factory (`lane_host.zig:41  proposers`;
    /// None: the built-in SuffixLookup at `min_match`).
    proposers: Mutex<Option<Box<dyn crate::lane_rounds::Proposers + Send>>>,
    /// A family's image frame key (`lane_host.zig:67  frame_key`; None or
    /// returning 0: text's frame).
    frame_key: Mutex<Option<FrameKey>>,
    /// The host's structured-reply compiler seam (upstream
    /// `LaneHost.constraint`): None leaves structured requests unconstrained
    /// until a safe compiler handoff is wired.
    pub(crate) reply_grammar: Mutex<Option<ReplyGrammar>>,
    /// TF_LANE_TRACE=<file>, opened at start from the env unless set before
    /// (`lane_host.zig:97  trace`).
    pub(crate) trace: Mutex<Option<Arc<crate::lane_trace::Trace>>>,
}

impl LaneHost {
    /// Upstream: `init` (lane_host.zig:86) — the info's loop_guard is enforced on.
    pub fn new(core: Core<'static>, info: Info) -> LaneHost {
        let enforced = info.of_lanes();
        let reports_fill = core.backend.reports_fill();
        let chunk_invariant = core.backend.chunk_invariant();
        LaneHost {
            shared: Arc::new((
                Mutex::new(Shared {
                    queued: Vec::new(),
                    admitted: Vec::new(),
                    filling: Vec::new(),
                    cancels: Vec::new(),
                    closing: false,
                    disk: crate::rows_ask::Disk::default(),
                    admissions: 0,
                }),
                Condvar::new(),
            )),
            core: Mutex::new(core),
            info: enforced,
            host_token: NEXT_HOST_TOKEN.fetch_add(1, AtomicOrdering::Relaxed),
            st: StatusState::new(),
            cache: None,
            memory_fn: None,
            keepalive_target: None,
            learner: Mutex::new(None),
            lone: Mutex::new(None),
            lessons: Mutex::new(Vec::new()),
            recall: Mutex::new(None),
            open_sink: Mutex::new(None),
            lesson_open: std::sync::atomic::AtomicBool::new(false),
            stale: std::sync::atomic::AtomicBool::new(false),
            page_disk: None,
            unread_limits: crate::lane_host_backlog::Limits::default(),
            pressure: Mutex::new(None),
            activity: None,
            weight_release: None,
            failure: None,
            health: None,
            kv: Mutex::new(None),
            thread: Mutex::new(None),
            on_thread: Mutex::new(None),
            myelin: Mutex::new(None),
            scores: Mutex::new(crate::lane_host_score::Queue::default()),
            closing: std::sync::atomic::AtomicBool::new(false),
            halt_reason: Mutex::new(None),
            prefix: Mutex::new(crate::lane_host_prefix::Wait::from_env()),
            decoded_rows: std::sync::atomic::AtomicBool::new(false),
            load: crate::lane_host_load::State::default(),
            capacity: Mutex::new(None),
            share: Mutex::new(crate::lane_host_decode_share::resolved(None, None)),
            srpt: Mutex::new(crate::lane_host_srpt::Srpt::from_env()),
            priority_age_ns: AtomicI64::new(
                crate::lane_host_admit::age_from_env().try_into().unwrap_or(i64::MAX),
            ),
            admit: Mutex::new(None),
            memory_lanes: AtomicI64::new(-1),
            warm_quiet_ns: AtomicU64::new(0),
            decode_cap: AtomicBool::new(crate::lane_host_decode_share::capped(None, None)),
            reports_fill_cache: AtomicBool::new(reports_fill),
            chunk_invariant_cache: AtomicBool::new(chunk_invariant),
            runnable_cache: AtomicU64::new(0),
            folded_memory: Mutex::new(None),
            mem_ops: crate::lane_host_memory::Queue::default(),
            memory_loop: AtomicBool::new(false),
            rounds: Mutex::new(None),
            pieces: Mutex::new(Vec::new()),
            finals: Mutex::new(Vec::new()),
            proposers: Mutex::new(None),
            frame_key: Mutex::new(None),
            reply_grammar: Mutex::new(None),
            trace: Mutex::new(None),
        }
    }

    /// A family's copy-proposer factory (upstream `h.proposers`, set before
    /// start).
    pub fn with_proposers(
        self,
        proposers: Box<dyn crate::lane_rounds::Proposers + Send>,
    ) -> LaneHost {
        *self.proposers.lock().unwrap_or_else(|e| e.into_inner()) = Some(proposers);
        self
    }

    /// Set or clear the copy-proposer factory on an existing host.
    pub fn set_proposers(
        &self,
        proposers: Option<Box<dyn crate::lane_rounds::Proposers + Send>>,
    ) {
        *self.proposers.lock().unwrap_or_else(|e| e.into_inner()) = proposers;
    }

    /// Make one request's proposer through the family's factory, when one is
    /// set; `None`: the host's built-in SuffixLookup (`lane_stream.zig:83`).
    pub(crate) fn make_proposer(
        &self,
        prompt: &[u32],
        eos: &[u32],
    ) -> Option<Result<Box<dyn crate::proposer::Proposer>, String>> {
        let mut guard = self.proposers.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_mut()
            .map(|p| p.make(prompt, eos))
    }

    /// A family's image frame key (upstream `h.frame_key`, set before start).
    pub fn with_frame_key(mut self, key: FrameKey) -> LaneHost {
        *self.frame_key.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(key);
        self
    }

    /// Set or clear the image frame key on an existing host.
    pub fn set_frame_key(&self, key: Option<FrameKey>) {
        *self.frame_key.lock().unwrap_or_else(|e| e.into_inner()) = key;
    }

    /// A host's structured-reply compiler seam (upstream
    /// `LaneHost.constraint`), set before start or on a running host.
    pub fn with_reply_grammar(mut self, grammar: ReplyGrammar) -> LaneHost {
        *self
            .reply_grammar
            .get_mut()
            .unwrap_or_else(|e| e.into_inner()) = Some(grammar);
        self
    }

    /// Set or clear the structured-reply compiler seam on an existing host.
    pub fn set_reply_grammar(&self, grammar: Option<ReplyGrammar>) {
        *self
            .reply_grammar
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = grammar;
    }

    /// An image query's frame: the family's key, or 0 for text/empty
    /// (`lane_cache_queue.zig:177`).
    pub(crate) fn frame_of(&self, images: &[Image<'_>]) -> u32 {
        if images.is_empty() {
            return 0;
        }
        match *self.frame_key.lock().unwrap_or_else(|e| e.into_inner()) {
            Some(f) => f(images),
            None => 0,
        }
    }

    /// A test's or caller's open trace; start keeps it and stop closes it
    /// (upstream `openInto` keeps a trace already set).
    pub fn with_trace(mut self, trace: crate::lane_trace::Trace) -> LaneHost {
        *self.trace.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(trace));
        self
    }

    /// The host's open trace, if any.
    pub(crate) fn trace_handle(&self) -> Option<Arc<crate::lane_trace::Trace>> {
        self.trace.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The host's prompt share settings (upstream `h.share`).
    pub fn share(&self) -> Share {
        *self.share.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Set the host's prompt share settings before start (tests and late wiring).
    pub fn set_share(&self, share: Share) {
        *self.share.lock().unwrap_or_else(|e| e.into_inner()) = share;
    }

    /// The host's SRPT order settings (upstream `h.srpt`).
    pub fn srpt(&self) -> crate::lane_host_srpt::Srpt {
        *self.srpt.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Set the host's SRPT settings before start (tests and late wiring).
    pub fn set_srpt(&self, srpt: crate::lane_host_srpt::Srpt) {
        *self.srpt.lock().unwrap_or_else(|e| e.into_inner()) = srpt;
    }

    /// The Folded Memory Weights v3 controller (upstream `h.folded_memory`,
    /// set before start).
    pub fn with_folded_memory(
        self,
        controller: Box<dyn tensorfold_core::memory_api::MemoryController + Send>,
    ) -> LaneHost {
        *self.folded_memory.lock().unwrap_or_else(|e| e.into_inner()) = Some(controller);
        self
    }

    /// Attach or replace the folded-memory controller on a running host
    /// (`host.folded_memory = ...`; a host started without one never polls
    /// memory ops, `lane_host_run.zig:22`).
    pub fn attach_folded_memory(
        &self,
        controller: Box<dyn tensorfold_core::memory_api::MemoryController + Send>,
    ) {
        *self.folded_memory.lock().unwrap_or_else(|e| e.into_inner()) = Some(controller);
    }

    pub(crate) fn folded_memory(
        &self,
    ) -> std::sync::MutexGuard<'_, Option<Box<dyn tensorfold_core::memory_api::MemoryController + Send>>> {
        self.folded_memory.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn has_folded_memory(&self) -> bool {
        self.folded_memory
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// Whether the engine loop polls folded-memory ops (chosen at start as
    /// upstream `lane_host_run.zig:22` chooses `loop(true)`/`loop(false)`).
    pub(crate) fn memory_loop(&self) -> bool {
        self.memory_loop.load(AtomicOrdering::Acquire)
    }

    /// Gives one folded-memory snapshot back to the controller
    /// (upstream `fm.dropSnap(fm.ctx, snap)`).
    pub(crate) fn drop_snap(&self, snap: tensorfold_core::memory_api::SnapHandle) {
        self.drop_snap_parts(snap.saved as usize, snap.at);
    }

    pub(crate) fn drop_snap_parts(&self, saved: usize, at: u32) {
        if saved == 0 {
            return;
        }
        if let Some(c) = self.folded_memory().as_mut() {
            c.drop_snap(tensorfold_core::memory_api::SnapHandle {
                saved: saved as *mut core::ffi::c_void,
                at,
            });
        }
    }

    pub(crate) fn is_closing(&self) -> bool {
        self.closing.load(std::sync::atomic::Ordering::Acquire)
            || self
                .shared
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .closing
    }

    pub(crate) fn notify_all(&self) {
        self.shared.1.notify_all();
    }

    /// The family's admission pool fit predicate (upstream `Info.admit`).
    pub fn with_admit(
        self,
        fits: impl Fn(u32, u32) -> bool + Send + Sync + 'static,
    ) -> LaneHost {
        self.set_admit(fits);
        self
    }

    /// Set the admission pool fit predicate on an existing host (tests and late wiring).
    pub fn set_admit(&self, fits: impl Fn(u32, u32) -> bool + Send + Sync + 'static) {
        *self.admit.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(fits));
    }

    /// `priority_age_ns` (upstream `lane_host.zig:91`): nanoseconds a
    /// background request must wait before it may precede foreground work.
    pub fn priority_age_ns(&self) -> i128 {
        i128::from(self.priority_age_ns.load(AtomicOrdering::Acquire))
    }

    /// Set the priority-aging threshold in nanoseconds (tests and late wiring).
    pub fn set_priority_age_ns(&self, ns: i128) {
        self.priority_age_ns.store(
            ns.try_into().unwrap_or(i64::MAX),
            AtomicOrdering::Release,
        );
    }

    /// Lanes the backend had memory for at its last `LaneMemory`, if limited.
    pub(crate) fn memory_lanes(&self) -> Option<usize> {
        let v = self.memory_lanes.load(AtomicOrdering::Acquire);
        if v < 0 { None } else { Some(v as usize) }
    }

    /// Record the backend's lane-memory limit (`lane_host.zig:76`).
    pub(crate) fn set_memory_lanes(&self, lanes: Option<usize>) {
        let v = match lanes {
            Some(n) => n.min(i64::MAX as usize) as i64,
            None => -1,
        };
        self.memory_lanes.store(v, AtomicOrdering::Release);
    }

    /// The warm pass's quiet wait in nanoseconds (`lane_host.zig:80  warm_quiet`).
    pub fn warm_quiet_ns(&self) -> u64 {
        self.warm_quiet_ns.load(AtomicOrdering::Acquire)
    }

    /// Set the warm pass's quiet wait in nanoseconds (tests and late wiring).
    pub fn set_warm_quiet_ns(&self, ns: u64) {
        self.warm_quiet_ns.store(ns, AtomicOrdering::Release);
    }

    /// Set the warm pass's quiet wait from a builder (upstream `h.warm_quiet = ...`).
    pub fn with_warm_quiet_ns(mut self, ns: u64) -> LaneHost {
        self.warm_quiet_ns = AtomicU64::new(ns);
        self
    }

    /// Whether an explicit share offers the chunk cap (upstream `h.decode_cap`).
    pub fn decode_cap(&self) -> bool {
        self.decode_cap.load(AtomicOrdering::Acquire)
    }

    /// Resolve the flag/env/default share into the host (upstream `init`'s
    /// `fill.decodeShare.resolved` + `capped`; the port's Info carries no
    /// `decode_share` fields yet, so the family passes them here).
    pub fn with_decode_shares(
        self,
        decode_share: Option<f64>,
        default_decode_share: Option<f64>,
    ) -> LaneHost {
        self.set_decode_shares(decode_share, default_decode_share);
        self
    }

    /// Set the flag/default decode shares on an existing host (before start).
    pub fn set_decode_shares(
        &self,
        decode_share: Option<f64>,
        default_decode_share: Option<f64>,
    ) {
        *self.share.lock().unwrap_or_else(|e| e.into_inner()) =
            crate::lane_host_decode_share::resolved(decode_share, default_decode_share);
        self.decode_cap.store(
            crate::lane_host_decode_share::capped(decode_share, default_decode_share),
            AtomicOrdering::Release,
        );
    }

    /// The `capacity` group's source, set before start (upstream
    /// `LaneHost.capacity = .{ .mode = ... }`).
    pub fn with_capacity(mut self, mode: tensorfold_core::load_ledger::Mode) -> LaneHost {
        *self.capacity.get_mut().unwrap_or_else(|e| e.into_inner()) =
            Some(crate::lane_host_load::Source { mode });
        self
    }

    /// Set or clear the host's capacity source (tests and late wiring).
    pub fn set_capacity(&self, capacity: Option<crate::lane_host_load::Source>) {
        *self.capacity.lock().unwrap_or_else(|e| e.into_inner()) = capacity;
    }

    /// The awake clock the load accounting reads (upstream `h.io`); None: the
    /// process monotonic clock.
    pub fn with_load_clock(
        self,
        read: impl Fn() -> i128 + Send + Sync + 'static,
    ) -> LaneHost {
        self.load.set_clock(Arc::new(read));
        self
    }

    /// Engine.load: attach (Some) or detach (None) this host's load-ledger
    /// producer (`lane_host_load.zig:50  pub fn attach`).
    pub fn attach_load(&self, producer: Option<Arc<dyn tensorfold_core::load_ledger::LoadProducer>>) {
        crate::lane_host_load::attach(self, producer);
    }

    /// Publish the host's load groups now (the caller has no host or job lock).
    pub fn publish_load(&self) {
        crate::lane_host_load::publish(self);
    }

    pub(crate) fn reports_fill(&self) -> bool {
        if let Ok(core) = self.core.try_lock() {
            let reports = core.backend.reports_fill();
            self.reports_fill_cache
                .store(reports, AtomicOrdering::Release);
            reports
        } else {
            self.reports_fill_cache.load(AtomicOrdering::Acquire)
        }
    }

    pub(crate) fn chunk_invariant(&self) -> bool {
        if let Ok(core) = self.core.try_lock() {
            let invariant = core.backend.chunk_invariant();
            self.chunk_invariant_cache
                .store(invariant, AtomicOrdering::Release);
            invariant
        } else {
            self.chunk_invariant_cache.load(AtomicOrdering::Acquire)
        }
    }

    pub(crate) fn runnable(&self) -> usize {
        if let Ok(core) = self.core.try_lock() {
            let n = core.runnable();
            self.runnable_cache
                .store(n as u64, AtomicOrdering::Release);
            n
        } else {
            self.runnable_cache.load(AtomicOrdering::Acquire) as usize
        }
    }

    /// The page-disk lane queue seam (upstream's `h.host.page_disk = tier`, set
    /// before start).
    pub fn with_page_disk(
        mut self,
        disk: Box<dyn crate::lane_host_fetch::PageDiskQueue>,
    ) -> LaneHost {
        self.page_disk = Some(crate::lane_host_fetch::PageDiskSlot::new(disk));
        self
    }

    pub(crate) fn page_disk_queue(&self) -> Option<&dyn crate::lane_host_fetch::PageDiskQueue> {
        self.page_disk.as_ref().map(|d| d.get())
    }

    pub(crate) fn shared_handle(&self) -> &Arc<(Mutex<Shared>, Condvar)> {
        &self.shared
    }

    pub(crate) fn cache_handle(
        &self,
    ) -> Option<&Arc<Mutex<Box<dyn crate::prompt_cache::CacheStore>>>> {
        self.cache.as_ref()
    }

    /// A bare host over a leaked fake core for the fetch-queue tests that never
    /// start the engine thread.
    #[cfg(test)]
    pub(crate) fn test_host(lanes: u32) -> LaneHost {
        let cfg: &'static crate::config::Config = Box::leak(Box::new(
            crate::config::Config::new(&crate::config::Model::default(), 1, 0)
                .expect("the test config"),
        ));
        let fake: &'static mut crate::fake::Fake =
            Box::leak(Box::new(crate::fake::Fake::new()));
        let clock: &'static mut crate::backend::FixedClock =
            Box::leak(Box::new(crate::backend::FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, fake, clock);
        LaneHost::new(
            core,
            Info {
                lanes,
                ..Info::default()
            },
        )
    }

    /// A job for the prompt-progress walks: the caller owns the request,
    /// the sink and the stream (upstream's `Host.Job` literal in
    /// `lane_host_progress_test.zig`).
    #[cfg(test)]
    pub(crate) fn progress_test_job(
        id: Id,
        request: Box<Request<'static>>,
        sink: Box<dyn EventSink + Send>,
        stream: Box<Stream<'static>>,
    ) -> Job {
        Job {
            id,
            request,
            sink: Some(sink),
            stream: Some(stream),
            delivered: 0,
            rows_delivered: 0,
            began: None,
            prefilled: None,
            decoded_mark: None,
            entry: None,
            marks: Vec::new(),
            reached: 0,
            prefix: crate::lane_host_prefix::Waiting::default(),
            kept0: 0,
            started: false,
            lone_prefill_sent: false,
            progress_rows: 0,
            recall: RecallSlot::default(),
            fetch: crate::lane_host_fetch::Ticket::default(),
            backlog: crate::lane_host_backlog::Watch::default(),
            lease: tensorfold_core::kv_ledger::Lease::default(),
            fill_began: false,
            fill_wait: 0,
            fill_on: AtomicBool::new(false),
            load: crate::lane_host_load::Pass::default(),
            fell_back: false,
            wait_reason: tensorfold_core::wait_reason::Wait::EngineBusy,
            submitted: 0,
            admitted_ns: None,
            fill_lent_ns: 0.0,
            seq: 0,
            waits_since: None,
            lent: None,
            cache_promise: crate::prompt_cache_reserve::Room::default(),
            request_gen: 0,
            frame: 0,
            key: Vec::new(),
            memory_snap: None,
            memory_prompt: Vec::new(),
            memory_refused: false,
            memory_version: None,
            scoped: None,
            handover_refused: false,
            why: crate::why::Why::default(),
        }
    }

    /// A job for the fetch-queue tests (the fields `submit` fills, no sink).
    #[cfg(test)]
    pub(crate) fn test_job(&self, id: Id, request: Box<Request<'static>>) -> Arc<Mutex<Job>> {
        Arc::new(Mutex::new(Job {
            id,
            request,
            sink: None,
            stream: None,
            delivered: 0,
            rows_delivered: 0,
            began: None,
            prefilled: None,
            decoded_mark: None,
            entry: None,
            marks: Vec::new(),
            reached: 0,
            prefix: crate::lane_host_prefix::Waiting::default(),
            kept0: 0,
            started: false,
            lone_prefill_sent: false,
            progress_rows: 0,
            recall: RecallSlot::default(),
            fetch: crate::lane_host_fetch::Ticket::default(),
            backlog: crate::lane_host_backlog::Watch::default(),
            lease: tensorfold_core::kv_ledger::Lease::default(),
            fill_began: false,
            fill_wait: 0,
            fill_on: AtomicBool::new(false),
            load: crate::lane_host_load::Pass::default(),
            fell_back: false,
            wait_reason: tensorfold_core::wait_reason::Wait::EngineBusy,
            submitted: 0,
            admitted_ns: None,
            fill_lent_ns: 0.0,
            seq: 0,
            waits_since: None,
            lent: None,
            cache_promise: crate::prompt_cache_reserve::Room::default(),
            request_gen: 0,
            frame: 0,
            key: Vec::new(),
            memory_snap: None,
            memory_prompt: Vec::new(),
            memory_refused: false,
            memory_version: None,
            scoped: None,
            handover_refused: false,
            why: crate::why::Why::default(),
        }))
    }

    #[cfg(test)]
    pub(crate) fn test_job_with_stream(
        &self,
        id: Id,
        request: Box<Request<'static>>,
        stream: Box<Stream<'static>>,
    ) -> Arc<Mutex<Job>> {
        let job = self.test_job(id, request);
        {
            let mut j = job.lock().unwrap();
            j.stream = Some(stream);
            j.started = true;
        }
        job
    }

    #[cfg(test)]
    pub(crate) fn test_push_queued(&self, job: &Arc<Mutex<Job>>) {
        self.lock().queued.push(Arc::clone(job));
    }

    #[cfg(test)]
    pub(crate) fn test_push_admitted(&self, job: &Arc<Mutex<Job>>) {
        self.lock().admitted.push(Arc::clone(job));
    }

    #[cfg(test)]
    pub(crate) fn test_push_filling(&self, job: &Arc<Mutex<Job>>) {
        self.lock().filling.push(Arc::clone(job));
    }

    /// The prefix wait's bound and counters (`lane_host_prefix::Wait`).
    pub fn prefix_wait(&self) -> crate::lane_host_prefix::Wait {
        *self.prefix.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Set the prefix wait's bound in nanoseconds (tests and late wiring).
    pub fn set_prefix_wait_ns(&self, ns: i128) {
        self.prefix.lock().unwrap_or_else(|e| e.into_inner()).ns = ns;
    }

    /// `halt`'s reason, None when the host was stopped by a close.
    pub fn halt_reason(&self) -> Option<String> {
        self.halt_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// The prompt-cache store the engine hands the host (upstream's
    /// `h.host.cache = &h.cache.?`, metal.zig:165): the kept states, the
    /// pass's keeps going through it.
    pub fn with_cache(
        mut self,
        store: Box<dyn crate::prompt_cache::CacheStore>,
    ) -> LaneHost {
        self.cache = Some(Arc::new(Mutex::new(store)));
        self
    }

    /// Advertise the cache capabilities: warm turns follow the store, so a
    /// cache-less start claims none (upstream `advertiseCache`,
    /// lane_host.zig:112).
    pub fn advertise_cache(&mut self, kept: bool) {
        self.info.prompt_cache = kept;
        self.info.warm_turns = kept;
    }

    /// Device memory in bytes for /v1/memory (upstream's `memoryFn`,
    /// lane_host.zig:217 — set by the native hosts that hold a GPU).
    pub fn with_memory(
        mut self,
        read: impl Fn(bool) -> Option<Memory> + Send + Sync + 'static,
    ) -> LaneHost {
        self.memory_fn = Some(Arc::new(read));
        self
    }

    /// The host's prompt-cache store, for the server's wiring after the
    /// builder chain (upstream's `h.host.cache = &h.cache.?`, set at
    /// open; the port's accessor keeps the same single-writer order).
    pub fn cache_store(&self) -> Option<&Arc<Mutex<Box<dyn crate::prompt_cache::CacheStore>>>> {
        self.cache.as_ref()
    }

    /// The backend prefills `Request.decode_spans` with decoded rows' bits
    /// (upstream `lane_host.zig:64  decoded_rows`).
    pub fn with_decoded_rows(self, decoded: bool) -> LaneHost {
        self.decoded_rows
            .store(decoded, std::sync::atomic::Ordering::Release);
        self
    }

    /// Set the decoded-rows flag on an existing host (the upstream field is
    /// plain; before start is its only writer).
    pub fn set_decoded_rows(&self, decoded: bool) {
        self.decoded_rows
            .store(decoded, std::sync::atomic::Ordering::Release);
    }

    /// Whether the backend keys decoded rows' bits.
    pub fn decoded_rows(&self) -> bool {
        self.decoded_rows.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Engine.imprint: an ask queued for the engine thread; false when the
    /// host is closing or has no store for a flush (upstream
    /// `lane_host_rows.zig:27  ask`).
    pub fn imprint_ask(&self, ask: crate::rows_ask::Queued) -> bool {
        crate::lane_host_rows::ask(self, ask)
    }

    /// Engine.drain, and stop's first half: no more admissions, what is left
    /// cancelled, the thread joined (upstream `lane_host_rows.zig:13  drain`).
    pub fn drain(&self) {
        crate::lane_host_rows::drain_thread(self);
    }

    /// One idle turn for the engine thread: an expiry sweep or a writer step
    /// when due (upstream `lane_host_rows.zig:95  idle`).
    pub fn idle_turn(&self) -> bool {
        crate::lane_host_rows::idle_turn(self)
    }

    /// The family's queue as the idle keepalive's tick closure (upstream
    /// metal.zig:185's `h.host.keepalive_target = …` — one tiny commit
    /// that keeps macOS's residency wired).
    pub fn with_keepalive(
        mut self,
        tick: Arc<dyn Fn() + Send + Sync>,
    ) -> LaneHost {
        self.keepalive_target = Some(tick);
        self
    }

    /// The family's Sliding Weights learner (upstream metal.zig:188's
    /// `h.host.learner = s.hook()` — set when --slide arms the host).
    pub fn with_learner(mut self, learner: Box<dyn Learner + Send>) -> LaneHost {
        *self.learner.get_mut().unwrap() = Some(learner);
        self
    }

    /// The backend's lone-stream driver (upstream metal.zig:179's
    /// `h.host.lone = { .ctx = h, .run = Host.lone }` when the family
    /// has an MTP head).
    pub fn with_lone(mut self, driver: LoneDriver) -> LaneHost {
        *self.lone.get_mut().unwrap() = Some(driver);
        self
    }

    /// Set the lone driver on the running host (upstream's mutable
    /// `host.lone = .{...}` assignment after start — lane_host.zig:194's
    /// test walk reaches in the same way).
    pub fn set_lone(&self, driver: LoneDriver) {
        *self.lone.lock().unwrap() = Some(driver);
    }

    /// Slow-reader limits for streamed replies (upstream `unread_limits`,
    /// set before start).
    pub fn with_unread_limits(mut self, limits: crate::lane_host_backlog::Limits) -> LaneHost {
        self.unread_limits = limits;
        self
    }

    /// The memory-pressure governor (upstream `pressure = .fromEnv()`, set by
    /// the family before start).
    pub fn with_pressure(mut self, governor: tensorfold_core::memory_pressure::Governor) -> LaneHost {
        self.pressure = Mutex::new(Some(governor));
        self
    }

    /// Set or clear the pressure governor on a host (tests and late wiring).
    pub fn set_pressure(&self, governor: Option<tensorfold_core::memory_pressure::Governor>) {
        *self.pressure.lock().unwrap_or_else(|e| e.into_inner()) = governor;
    }

    /// The governed pressure level, None when the host has no governor.
    pub fn pressure_level(&self) -> Option<tensorfold_core::memory_pressure::Level> {
        self.pressure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|g| g.level)
    }

    /// The backend's owned-work activity observer.
    pub fn with_activity(mut self, activity: crate::lane_activity::Activity) -> LaneHost {
        self.activity = Some(activity);
        self
    }

    /// The family's weight owner: restores before admission, releases at idle.
    pub fn with_weight_release(mut self, release: crate::lane_activity::WeightRelease) -> LaneHost {
        self.weight_release = Some(release);
        self
    }

    /// A family's failure observer (a round's or request's error).
    pub fn with_failure(mut self, failure: crate::lane_activity::Failure) -> LaneHost {
        self.failure = Some(failure);
        self
    }

    /// A backend readiness source (upstream `h.health = .{ .ctx, .read }`):
    /// a false reading refuses new submissions with `Closed` (labelled port
    /// adaptation: a safe closure in place of the ctx/fn-pointer source).
    pub fn with_health(mut self, read: impl Fn() -> bool + Send + Sync + 'static) -> LaneHost {
        self.health = Some(Box::new(read));
        self
    }

    fn healthy(&self) -> bool {
        self.health.as_ref().is_none_or(|read| read())
    }

    /// A priced KV ledger: admitted jobs promise their caches' bytes and return
    /// them as they end (upstream `Info.ledger`).
    pub fn with_ledger(
        mut self,
        total: u64,
        cost: impl Fn(u32, u32) -> u64 + Send + Sync + 'static,
    ) -> LaneHost {
        self.kv = Mutex::new(Some(crate::lane_host_ledger::ByteLedger::new(total, cost)));
        self
    }

    /// A KV ledger with an explicit byte configuration (standing streams or a
    /// paged pool).
    pub fn with_byte_ledger(mut self, ledger: crate::lane_host_ledger::ByteLedger) -> LaneHost {
        self.kv = Mutex::new(Some(ledger));
        self
    }

    /// A paged family's pool counts in this host's ledger, the only test its
    /// promises pass (#1943); before `start`.
    ///
    /// Upstream: `lane_host.zig:111  pub fn countPool`.
    pub fn count_pool(
        &mut self,
        pool: &mut tensorfold_core::kv_pool::Pool,
    ) -> Result<(), crate::lane_host_ledger::PoolHasHost> {
        crate::lane_host_ledger::count(self, pool)
    }

    /// The pool stops counting in this host's ledger and admits on its own
    /// pages again.
    ///
    /// Upstream: `lane_host.zig:115  pub fn uncountPool`.
    pub fn uncount_pool(&mut self) {
        crate::lane_host_ledger::uncount(self);
    }

    /// This host's stable identity (safe stand-in for upstream's `&LaneHost`
    /// pointer a counted pool records).
    pub fn host_token(&self) -> usize {
        self.host_token
    }

    /// Whether this host has a KV ledger and it is idle (labelled accessor
    /// for upstream `host.kv.?.idle()`).
    pub fn kv_ledger_idle(&self) -> bool {
        self.kv
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|hl| hl.ledger.idle())
    }

    /// This host's KV ledger total, if one is attached (labelled accessor for
    /// upstream `host.kv.?.total`).
    pub fn kv_ledger_total(&self) -> Option<u64> {
        self.kv
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|hl| hl.ledger.total)
    }

    /// Slow-reader limits, for a host built on the test thread.
    #[cfg(test)]
    pub(crate) fn set_unread_limits(&mut self, limits: crate::lane_host_backlog::Limits) {
        self.unread_limits = limits;
    }

    /// The host's slow-reader limits.
    pub(crate) fn unread_limits(&self) -> &crate::lane_host_backlog::Limits {
        &self.unread_limits
    }

    /// Restore weights before work that reads them (upstream
    /// `lane_activity.restoreWork`): a refusal logs and refuses admission.
    pub(crate) fn restore_work(&self) -> Result<(), crate::lane_activity::Busy> {
        crate::lane_activity::restore_work(self.weight_release.as_ref())
    }

    /// Restore weights before queueing; a refusal is Busy (upstream
    /// `lane_activity.restore`).
    fn restore_weights(&self) -> Result<(), SubmitError> {
        crate::lane_activity::restore_work(self.weight_release.as_ref())
            .map_err(|_| SubmitError::Busy)
    }

    /// Tell the backend's failure observer about an error.
    pub(crate) fn failure_hook(&self, text: &str) {
        crate::lane_activity::failed(self.failure.as_ref(), text);
    }

    /// The host's busy state for an idle weight release, from the shared lock.
    pub(crate) fn busy_state(&self, shared: &Shared) -> crate::lane_activity::BusyState {
        let active = self
            .core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_count();
        let lessons = self.lessons.lock().unwrap_or_else(|e| e.into_inner()).len();
        crate::lane_activity::BusyState {
            queued: shared.queued.len(),
            admitted: shared.admitted.len(),
            filling: shared.filling.len(),
            cancels: shared.cancels.len(),
            active,
            scores: crate::lane_host_score::pending(self),
            mem_ops: crate::lane_host_memory::pending(self),
            lesson_open: self
                .lesson_open
                .load(std::sync::atomic::Ordering::Acquire),
            lessons,
        }
    }

    /// Return a job's KV lease (idempotent once its lease is empty).
    pub(crate) fn release_lease(&self, job: &mut Job) {
        self.set_memory_lanes(None); // a lane may have freed: the next admission asks the backend again
        crate::lane_host_ledger::release(self, job);
    }

    /// Upstream: `start` (lane_host.zig:92) — the engine thread, 16 MiB of stack.
    /// A round planner needs a backend with prompt pieces and no priced ledger
    /// (`error.LedgerWithRounds`, `error.PiecesUnsupported`); `try_start`
    /// returns those refusals, `start` keeps the port's infallible signature.
    pub fn try_start(self) -> Result<Arc<LaneHost>, &'static str> {
        let host = Arc::new(self);
        if host.has_rounds() {
            if crate::lane_host_ledger::priced(&host) {
                return Err("LedgerWithRounds");
            }
            if !host
                .core
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .backend
                .has_pieces()
            {
                return Err("PiecesUnsupported");
            }
        }
        host.memory_loop
            .store(host.has_folded_memory(), AtomicOrdering::Release);
        {
            let mut trace = host.trace.lock().unwrap_or_else(|e| e.into_inner());
            if trace.is_none() {
                *trace = crate::lane_trace::Trace::from_env().map(Arc::new);
            }
        }
        let thread_host = Arc::clone(&host);
        let thread = std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(move || run(thread_host))
            .expect("the engine thread starts");
        *host.thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(thread);
        Ok(host)
    }

    /// Upstream: `start` (lane_host.zig:92) — the engine thread, 16 MiB of stack.
    pub fn start(self) -> Arc<LaneHost> {
        self.try_start().expect("the engine thread starts")
    }

    /// Install a family round planner before start (`host.rounds = ...`).
    pub fn with_rounds(mut self, planner: Box<dyn crate::lane_rounds::Planner + Send>) -> LaneHost {
        *self.rounds.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(planner);
        self
    }

    /// Set the round planner (`host.rounds = ...`).
    pub fn set_rounds(&self, planner: Option<Box<dyn crate::lane_rounds::Planner + Send>>) {
        *self.rounds.lock().unwrap_or_else(|e| e.into_inner()) = planner;
    }

    /// Whether a family round planner drives this host.
    pub(crate) fn has_rounds(&self) -> bool {
        self.rounds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// Tell the round planner a job left the host ([`crate::lane_rounds::Planner::left`]).
    pub(crate) fn planner_left(&self, key: usize) {
        if let Some(p) = self
            .rounds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            p.left(key);
        }
    }

    /// Upstream: `stop` (lane_host.zig:97) — stop admitting and cancel what is
    /// left; the engine thread exits once every job has finished. The
    /// queued lessons still waiting finish with the close's done
    /// (lane_host.zig:104).
    pub fn stop(&self) {
        // Upstream stop calls rows_host.drainThread first (lane_host.zig:98):
        // closing, waking, and joining the engine thread.
        crate::lane_host_rows::drain_thread(self);
        // The engine thread has ended every job: warn on a lease that never
        // came back, and detach any paged pool from the ledger.
        crate::lane_host_ledger::check_idle(self);
        crate::lane_host_ledger::uncount(self);
        // Asks left when the engine stops: answered as having no disk states.
        crate::lane_host_rows::close(self);
        // Upstream stop calls fetch.stop after the engine thread drained
        // (lane_host_fetch.zig:70).
        crate::lane_host_fetch::stop(self);
        crate::lane_host_score::close(self);
        crate::lane_host_memory::close(self);
        let closed = "the engine closed";
        for l in self.lessons.lock().unwrap().drain(..) {
            unsafe {
                (*l.sink.0).event(LearnEvent::Done {
                    message: closed,
                    before_begin: false,
                });
            }
        }
        // upstream stop: lane_trace.drop(&h.trace)
        self.trace.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    /// Stop at the next round boundary: what is left fails with `reason`
    /// (upstream `lane_halt.zig:6  pub fn halt`). Joins the engine thread; a
    /// second halt is a no-op for the already joined thread.
    pub fn halt(&self, reason: impl Into<String>) {
        *self.halt_reason.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason.into());
        self.closing.store(true, std::sync::atomic::Ordering::Release);
        {
            let (shared, wake) = &*self.shared;
            let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
            g.closing = true;
            wake.notify_all();
        }
        self.join_thread();
    }

    /// Join the engine thread when it is not the caller (the engine thread
    /// never joins itself).
    pub(crate) fn join_thread(&self) {
        let handle = self
            .thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(handle) = handle
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }

    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, Shared> {
        self.shared.0.lock().unwrap()
    }

    pub(crate) fn wake_condvar(&self) -> &std::sync::Condvar {
        &self.shared.1
    }

    pub(crate) fn engine_status_start(&self) {
        self.st.engine_start();
    }

    /// Set the per-thread initializer that runs first on the engine thread
    /// (upstream `lane_host.zig:81  on_thread`).
    pub fn with_on_thread(mut self, init: ThreadInit) -> LaneHost {
        *self.on_thread.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(init);
        self
    }

    /// Set the initializer after construction (`lane_job.zig`'s host field
    /// is plain upstream; the port's mutex keeps the host Sync).
    pub fn set_on_thread(&self, init: ThreadInit) {
        *self.on_thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(init);
    }

    /// Set the Myelin hook before or after start (upstream `h.myelin = ...`).
    pub fn with_myelin(
        mut self,
        hook: Box<dyn tensorfold_core::myelin_api::MyelinHook + Send>,
    ) -> LaneHost {
        *self.myelin.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(hook);
        self
    }

    pub fn set_myelin(
        &self,
        hook: Box<dyn tensorfold_core::myelin_api::MyelinHook + Send>,
    ) {
        *self.myelin.lock().unwrap_or_else(|e| e.into_inner()) = Some(hook);
    }

    /// The attached Myelin hook's control surface, if any
    /// (`lane_host_myelin.zig:5  apiFn`).
    pub fn with_myelin_api<R>(
        &self,
        f: impl FnOnce(Option<&mut dyn tensorfold_core::myelin_api::MyelinApi>) -> R,
    ) -> R {
        crate::lane_host_myelin::with_api(self, f)
    }

    /// Wakes the engine thread when the background Myelin compiler finishes a
    /// shader candidate (`lane_host_myelin.zig:12  wake`).
    pub fn wake_for_myelin(&self) {
        crate::lane_host_myelin::wake(self);
    }
}

/// A snapshot of the filling list (callers lock each job as they read it).
pub(crate) fn filling_jobs(h: &LaneHost) -> Vec<Arc<Mutex<Job>>> {
    h.lock().filling.clone()
}

/// Upstream: `lane_host_status.zig:149-187 fillTotals`: a filling prompt's
/// total tokens, tokens left, unknown flag and fill marker from the
/// admitted jobs whose pass has not yet reported (`fill_on`). The caller
/// holds the host lock.
fn fill_totals_locked(h: &LaneHost, shared: &Shared, out: &mut Status) {
    let reports_fill = h.reports_fill();
    let mut total: u64 = 0;
    let mut left: u64 = 0;
    let mut filling = false;
    let mut run: u64 = 0;
    for job in &shared.admitted {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        if !j.fill_on.load(AtomicOrdering::Acquire) || j.request.background {
            continue; // a warm pass prefills the next turn: no fill
        }
        filling = true;
        let mut fields = [0u8; 16];
        fields[..8].copy_from_slice(&j.id.to_le_bytes());
        fields[8..].copy_from_slice(&j.seq.to_le_bytes());
        let h = tensorfold_core::wyhash::Wyhash::hash(0, &fields);
        run = run.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ h;
        if !reports_fill {
            continue;
        }
        let prompt = j.request.prompt.len() as u64;
        let filled = j
            .stream
            .as_ref()
            .map_or(0, |s| u64::from(s.fill_at.load(AtomicOrdering::Relaxed)));
        total += prompt;
        left += prompt.saturating_sub(filled);
    }
    if !filling {
        return;
    }
    if reports_fill {
        out.fill_prompt_tokens = Some(total.min(u64::from(u32::MAX)) as u32);
        out.fill_tokens_left = Some(left.min(u64::from(u32::MAX)) as u32);
    } else {
        out.fill_unknown = true;
    }
    run &= (1u64 << 53) - 1; // JSON numbers stay exact to 2^53
    out.fill_run = if run == 0 { 1 } else { run };
}


impl Engine for LaneHost {
    fn info(&self) -> Info {
        let mut info = self.info.clone();
        // Upstream `lane_host.zig:204-205 infoFn`: its store uses the cache
        // key; Recall skips salted requests.
        info.cache_salt = self.cache.is_some() || self.page_disk.is_some();
        info
    }

    /// The server downcasts to this host for the Myelin control surface
    /// (upstream `engine_api.zig`'s optional `myelin` slot).
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    /// Upstream: `engine_api.zig:331  vtable.imprint` — the rows ask queued on
    /// the engine thread; false when the host is closing or has no store.
    fn imprint(&self, ask: Box<dyn std::any::Any + Send + Sync>) -> bool {
        match ask.downcast::<crate::rows_ask::Queued>() {
            Ok(queued) => self.imprint_ask(*queued),
            Err(_) => false,
        }
    }

    /// Upstream: `keepaliveFn` (lane_host.zig:161) — the family's queue
    /// as a keepalive target, when it set one.
    fn keepalive(&self) -> Option<std::sync::Arc<dyn Fn() + Send + Sync>> {
        self.keepalive_target.clone()
    }

    /// Upstream: `learnFn` (lane_host.zig:118) — the request copied into
    /// the lesson queue under the lock; the engine thread steps it when
    /// nothing else waits. `Unsupported` without a learner, `Closed`
    /// once the host closes.
    fn learn(
        &self,
        request: &LearnRequest<'_>,
        sink: &mut dyn LearnSink,
    ) -> Result<(), LearnError> {
        {
            let shared = self.lock();
            if shared.closing {
                return Err(LearnError::Closed);
            }
        }
        {
            let learner = self.learner.lock().unwrap();
            let Some(learner) = learner.as_ref() else {
                return Err(LearnError::Unsupported);
            };
            if request.audit.is_some() && !learner.read_only_audit() {
                return Err(LearnError::Unsupported);
            }
        }
        // an audit cannot answer while a put-back has not reached the device
        if request.audit.is_some() && self.stale.load(std::sync::atomic::Ordering::Acquire) {
            return Err(LearnError::Busy);
        }
        // upstream `lane_host_learn.zig:15`: restore work before queueing
        if self.restore_work().is_err() {
            return Err(LearnError::Busy);
        }
        // the erased sink pointer: the caller's frame waits on the
        // host's done before it returns (upstream's contract — the
        // sink stays valid until done), so the cross-thread pointer
        // names live memory the whole wait
        let sink_ptr: *mut (dyn LearnSink + '_) = sink;
        let sink_ptr = unsafe {
            std::mem::transmute::<*mut (dyn LearnSink + '_), *mut dyn LearnSink>(sink_ptr)
        };
        self.lessons.lock().unwrap().push(QueuedLesson {
            lesson: OwnedLesson::from_borrowed(request),
            sink: SinkRef(sink_ptr),
        });
        let (_, wake) = &*self.shared;
        wake.notify_all();
        Ok(())
    }

    /// Upstream: `submitFn` (lane_host.zig:165) — a job queued foreground-first,
    /// then the engine thread wakes. The spans validate where the contract's own
    /// wrapper validates them (engine_api.zig:292).
    fn submit(
        &self,
        id: Id,
        request: Box<Request<'static>>,
        sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError> {
        let spans: Vec<cache_modes::Span> = request
            .decode_spans
            .iter()
            .map(|s| [s.start, s.end])
            .collect();
        cache_modes::validate(&spans).map_err(|_| SubmitError::InvalidSpans)?;
        tensorfold_engine::engine::validate_submit(&self.info, &request)?;
        if crate::lane_prompt_only::refuses(self, &request) {
            return Err(SubmitError::InvalidRequest);
        }
        let prompt_len = request.prompt.len();
        let submitted = crate::rows_io::now_ns();
        let job = Arc::new(Mutex::new(Job {
            id,
            request,
            sink: Some(sink),
            stream: None,
            delivered: 0,
            rows_delivered: 0,
            began: None,
            prefilled: None,
            decoded_mark: None,
            entry: None,
            marks: Vec::new(),
            reached: 0,
            prefix: crate::lane_host_prefix::Waiting::default(),
            kept0: 0,
            started: false,
            lone_prefill_sent: false,
            progress_rows: 0,
            recall: RecallSlot::default(),
            fetch: crate::lane_host_fetch::Ticket::default(),
            backlog: crate::lane_host_backlog::Watch::default(),
            lease: tensorfold_core::kv_ledger::Lease::default(),
            fill_began: false,
            fill_wait: 0,
            fill_on: AtomicBool::new(false),
            load: crate::lane_host_load::Pass::default(),
            fell_back: false,
            wait_reason: tensorfold_core::wait_reason::Wait::EngineBusy,
            submitted,
            admitted_ns: None,
            fill_lent_ns: 0.0,
            seq: 0,
            waits_since: None,
            lent: None,
            cache_promise: crate::prompt_cache_reserve::Room::default(),
            request_gen: 0,
            frame: 0,
            key: Vec::new(),
            memory_snap: None,
            memory_prompt: Vec::new(),
            memory_refused: false,
            memory_version: None,
            scoped: None,
            handover_refused: false,
            why: crate::why::Why::default(),
        }));
        if let Some(t) = self.trace_handle() {
            t.line(crate::lane_trace::Event {
                t0_ns: submitted,
                t1_ns: submitted,
                kind: crate::lane_trace::Kind::Submit,
                id,
                stream: 0,
                rows_from: 0,
                rows_to: prompt_len,
                ok: true,
            });
        }
        let background = job.lock().unwrap().request.background;
        let mut shared = self.lock();
        if shared.closing || self.closing.load(std::sync::atomic::Ordering::Acquire) || !self.healthy() {
            return Err(SubmitError::Closed);
        }
        if self.stale.load(std::sync::atomic::Ordering::Acquire) {
            return Err(SubmitError::Stale);
        }
        if crate::lane_host_pressure::refuses(self) {
            return Err(SubmitError::MemoryPressure);
        }
        self.restore_weights()?;
        let mut at = shared.queued.len();
        if !background {
            while at > 0 && shared.queued[at - 1].lock().unwrap().request.background {
                at -= 1;
            }
        }
        shared.queued.insert(at, job);
        drop(shared);
        crate::lane_host_load::note_started(self);
        crate::lane_host_load::publish(self);
        self.shared.1.notify_all();
        Ok(())
    }

    /// Upstream: `cancelFn` (lane_host.zig:187).
    fn cancel(&self, id: Id) {
        self.lock().cancels.push(id);
        self.shared.1.notify_all();
    }

    /// Upstream: `statusFn` (lane_host.zig:195).
    fn status(&self, stream_tokens: &mut [u32]) -> Status {
        let mut out = Status {
            preemptions: None,
            warming: false,
            ..Status::default()
        };
        {
            let shared = self.lock();
            out.running = shared.admitted.len() as u32;
            out.waiting = shared.queued.len() as u32;
            fill_totals_locked(self, &shared, &mut out);
        }
        self.st.read(&mut out, stream_tokens, std::time::Instant::now());
        out
    }

    /// Upstream: `memoryFn` (lane_host.zig:217) — none reported.
    fn memory(&self, reset_peak: bool) -> Option<Memory> {
        (self.memory_fn.as_ref()?)(reset_peak)
    }

    /// Upstream: `lane_host_score.zig:31  pub fn score` — only when the
    /// backend gives scores.
    fn score(
        &self,
        prompt: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, tensorfold_engine::ScoreError> {
        let supported = self
            .core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backend
            .has_score();
        if !supported {
            return Err(tensorfold_engine::ScoreError::Unsupported);
        }
        crate::lane_host_score::score(self, prompt, labels, logits, mass)
    }

    /// Upstream: `lane_host_score.zig:39  pub fn decide` — a backend with both
    /// score and decide gets the packed path.
    fn decide(&self, d: &mut tensorfold_engine::Decision<'_>) -> Result<(), tensorfold_engine::DecideError> {
        let (has_score, has_decide) = {
            let core = self
                .core
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            (core.backend.has_score(), core.backend.has_decide())
        };
        if !(has_score && has_decide) {
            return Err(tensorfold_engine::DecideError::Unsupported);
        }
        crate::lane_host_score::decide(self, d)
    }

    /// Upstream: `lane_host_rows.zig:13  drain` — finish disk writes and join
    /// the engine thread.
    fn drain(&self) {
        crate::lane_host_rows::drain_thread(self);
    }
}

/// The engine thread. Upstream: `run` (lane_host.zig:480).
fn run(h: Arc<LaneHost>) {
    if !crate::lane_thread::start(&h) {
        return;
    }
    if h.has_rounds() {
        crate::lane_rounds::run(&h);
        crate::lane_host_score::close(&h);
        return;
    }
    loop {
        // holds precede activity: waits are idle
        crate::lane_host_backlog::step(&h);
        let mut activity = h.activity.as_ref().map(|a| a.enter());
        crate::lane_host_end::take_cancels(&h);
        crate::lane_rounds::learn_refuse(&h);
        crate::lane_host_load::publish(&h);
        crate::lane_host_pressure::step(&h);
        crate::lane_host_rows::answer(&h);
        crate::lane_host_score::answer(&h);
        crate::lane_host_memory::answer_one_in_flight(&h);
        while admit_one(&h) {}
        crate::lane_host_fill::run(&h);
        crate::lane_host_load::publish(&h);
        note_live(&h);
        {
            let mut shared = h.lock();
            if shared.closing {
                let left = shared.queued.len() + shared.admitted.len();
                if left == 0 {
                    drop(shared);
                    // the open lesson ends with the close's done
                    // (upstream lane_host.zig:489)
                    if h.lesson_open.load(std::sync::atomic::Ordering::Acquire) {
                        h.learner.lock().unwrap().as_mut().unwrap().abort();
                        h.lesson_open
                            .store(false, std::sync::atomic::Ordering::Release);
                        if let Some(sink) = h.open_sink.lock().unwrap().take() {
                            unsafe {
                                (*sink.0).event(LearnEvent::Done {
                                    message: "the engine closed",
                                    before_begin: false,
                                });
                            }
                        }
                    }
                    // Upstream lane_host_run.zig:55 returns rows_host.flush(h):
                    // the waited writes finish under the stop budget.
                    flush_rows(&h);
                    crate::lane_host_score::close(&h);
                    return;
                }
                drop(shared);
                // Upstream: `closeAll` (lane_host.zig:538) — cancel everything
                // left; a halt's reason fails it instead (lane_halt.zig:17).
                crate::lane_host_end::close_all(&h);
                crate::lane_host_load::publish(&h);
                continue;
            }
            let active = h.core.lock().unwrap().active_count();
            if active == 0 {
                if !shared.filling.is_empty() {
                    drop(shared);
                    continue;
                }
                if crate::lane_host_memory::ready_locked(&h, &shared) {
                    drop(shared);
                    crate::lane_host_memory::answer(&h);
                    continue;
                }
                // learning runs only when nothing else waits: no stream,
                // queued request or cancel (upstream lane_host.zig:498)
                let learn_now = h.learner.lock().unwrap().is_some()
                    && (h.lesson_open.load(std::sync::atomic::Ordering::Acquire)
                        || !h.lessons.lock().unwrap().is_empty())
                    && shared.cancels.is_empty()
                    && shared.queued.is_empty()
                    && shared.admitted.is_empty();
                if learn_now {
                    drop(shared);
                    learn_step(&h);
                    continue;
                }
                // Upstream lane_host_run.zig:75: --myelin only, before an idle
                // weight release.
                if crate::lane_host_myelin::ready(&h, &shared) {
                    drop(shared);
                    let _ = crate::lane_host_myelin::step(&h);
                    continue;
                }
                if shared.cancels.is_empty()
                    && (shared.queued.is_empty()
                        || shared.admitted.len() >= h.info.lanes as usize
                        || queues_hold(&h, &shared))
                {
                    // Upstream lane_activity.idleRows: end owned work, release
                    // weights only at true idle, then give learned rows one
                    // idle turn (expiry sweep or writer step) outside the lock.
                    if let Some(mut scope) = activity.take() {
                        scope.end();
                    }
                    let busy = h.busy_state(&shared);
                    crate::lane_activity::idle(
                        h.weight_release.as_ref(),
                        shared.closing,
                        &busy,
                    );
                    let idle_action = crate::lane_host_rows::idle_action(&h, &mut shared);
                    if let Some(action) = idle_action {
                        drop(shared);
                        crate::lane_host_rows::run_idle_action(&h, action);
                        continue;
                    }
                    let (_, wake) = &*h.shared;
                    let _ = wake
                        .wait_timeout(shared, std::time::Duration::from_millis(100))
                        .unwrap();
                }
                continue;
            }
            drop(shared);
        }
        let round_start = std::time::Instant::now();
        let owed = h.share().debt_ns > 0; // a round is timed only while it pays a prompt step's debt down
        let srpt_on = h.srpt().on; // srpt samples every round's time and tokens
        let trace = h.trace_handle();
        let mut traced = trace
            .as_ref()
            .map(|t| crate::lane_trace::Event::round(t, h.core.lock().unwrap_or_else(|e| e.into_inner()).live.len()));
        let (stepped, before) = {
            let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the engine thread holds the core lock and every live
            // stream pointer is valid under the crate's invariants.
            let before = if srpt_on {
                unsafe { crate::lane_host_srpt::emitted_total_ptrs(&core.live) }
            } else {
                0
            };
            let r = core.step();
            (r, before)
        };
        if let (Some(t), Some(e)) = (&trace, traced.as_mut()) {
            if stepped.is_err() {
                t.end_failed(e);
            } else {
                t.end(e);
            }
        }
        if owed || srpt_on {
            let ns = round_start
                .elapsed()
                .as_nanos() as i64;
            if owed {
                h.share
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .rounded(ns);
            }
            if srpt_on {
                let live = h
                    .core
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .live
                    .clone();
                let mut srpt = h.srpt.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: the engine thread holds no other core borrow here and
                // the live list's pointers are valid until the next step.
                unsafe {
                    crate::lane_host_srpt::round_ptrs(&mut srpt, ns, &live, before);
                }
            }
        }
        match stepped {
            Ok(()) => {}
            Err(e) => crate::lane_host_end::fail_round(&h, &e.to_string()),
        }
        // Deliver: finished jobs leave the admitted list.
        crate::lane_host_end::deliver_pending(&h);
        crate::lane_host_load::publish(&h);
        lone_reclaim(&h);
    }
}

/// On close, the waiting rows writes finish (upstream `rows_host.flush`,
/// lane_host_rows.zig:110): scope stores return their budgets, a half-made
/// learned cut settles, and the writer drains under `stop_ns`.
pub(crate) fn flush_rows(h: &Arc<LaneHost>) {
    if let Some(cache) = h.cache_handle() {
        let mut store = cache.lock().unwrap_or_else(|e| e.into_inner());
        let _ = store.rows_flush(crate::rows_io::now_ns() + crate::lane_host_rows::STOP_NS);
    }
}

/// One unit of learning: open the next lesson if none is open, then
/// step it; moved weights drop every kept prompt (upstream
/// lane_host.zig:134 learnStep — the adapter's report events the host
/// maps onto the request's sink).
pub(crate) fn learn_step(h: &Arc<LaneHost>) {
    if !h.lesson_open.load(std::sync::atomic::Ordering::Acquire) {
        let entry = {
            let mut lessons = h.lessons.lock().unwrap();
            if lessons.is_empty() {
                return;
            }
            lessons.remove(0)
        };
        let sink = entry.sink;
        // an audit queued just before a step put a job stale cannot run
        // (upstream lane_host_learn.zig:43 blocked -> AuditUnresolved)
        if entry.lesson.audit.is_some()
            && h.stale.load(std::sync::atomic::Ordering::Acquire)
        {
            unsafe {
                (*sink.0).event(LearnEvent::Done {
                    message: "AuditUnresolved",
                    before_begin: true,
                });
            }
            return;
        }
        let began = h
            .learner
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .begin(&entry.lesson);
        if let Err(message) = began {
            // the failed begin reports done and consumes the lesson
            // (upstream lane_host.zig:141)
            unsafe {
                (*sink.0).event(LearnEvent::Done {
                    message: &message,
                    before_begin: true,
                });
            }
            return;
        }
        *h.open_sink.lock().unwrap() = Some(sink);
        h.lesson_open
            .store(true, std::sync::atomic::Ordering::Release);
    }
    let s: LearnerStep = h.learner.lock().unwrap().as_mut().unwrap().step();
    // learn requests still come in while stale, so the learner can try
    // the put-back again; replies wait for it (upstream lane_host_learn.zig:64)
    h.stale
        .store(s.stale, std::sync::atomic::Ordering::Release);
    if s.changed {
        if let Some(cache) = &h.cache {
            let mut store = cache.lock().unwrap_or_else(|e| e.into_inner());
            store.clear();
            store.scopes_clear(); // #2349: no scope keeps states of the old weights
        }
    }
    let sink = *h.open_sink.lock().unwrap();
    if let (Some(sink), Some(report)) = (sink, &s.report) {
        match report {
            LearnReport::Learned {
                recalled,
                steps,
                loss,
            } => unsafe {
                (*sink.0).event(LearnEvent::Learned {
                    recalled: *recalled,
                    steps: *steps,
                    loss: *loss,
                    neurons: &[],
                    candidate: false,
                });
            },
            LearnReport::Failed(message) => unsafe {
                (*sink.0).event(LearnEvent::Done {
                    message,
                    before_begin: false,
                });
            },
        }
    }
    if s.done && !matches!(s.report, Some(LearnReport::Failed(_))) {
        if let Some(sink) = sink {
            unsafe {
                (*sink.0).event(LearnEvent::Done {
                    message: "",
                    before_begin: false,
                });
            }
        }
        *h.open_sink.lock().unwrap() = None;
    }
    h.lesson_open
        .store(!s.done, std::sync::atomic::Ordering::Release);
}

/// Whether the lone driver takes `j`'s request: a scoped job's restore must
/// be checked before its first token (the fill path does); plain, sampled,
/// logprobs, a budget or a grammar when supported.
/// Upstream: `lane_host_lone.zig:15  fn takes`.
fn lone_takes(h: &LaneHost, j: &Job) -> bool {
    let r: &Request<'static> = &j.request;
    let lone_slot = h.lone.lock().unwrap_or_else(|e| e.into_inner());
    let Some(lone) = lone_slot.as_ref() else {
        return false;
    };
    if r.scope != 0 {
        return false;
    }
    let think = lone.min_budget > 0 && (r.think_budget == 0 || r.think_budget > lone.min_budget);
    !((r.sampling.is_some() && !lone.sampled)
        || (!r.drafts && !lone.plain)
        || ((r.think_budget > 0 || r.loop_guard) && !think)
        || r.call.is_some()
        || (r.structure.is_some() && !lone.structures)
        || (r.logprobs.is_some() && !lone.logprobs)
        || r.prompt_logprobs.is_some())
}

/// A foreground request is queued ahead of background ones (the caller holds
/// the lock when passing `shared`).
fn lone_foreground_waiting(shared: &Shared) -> bool {
    shared.queued.first().is_some_and(|job| {
        !job.lock()
            .unwrap_or_else(|e| e.into_inner())
            .request
            .background
    })
}

/// An idle backend driver takes a lone drafted request.
/// Upstream: `lane_host_lone.zig:8  pub fn fits`.
fn lone_fits(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    let takes = {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        lone_takes(h, &j)
    };
    if !takes {
        return false;
    }
    let shared = h.lock();
    shared.admitted.len() == 1
        && !lone_foreground_waiting(&shared)
        && shared.cancels.is_empty()
        && h.core.lock().unwrap().active_count() == 0
}

/// After a round: the lane core's last live stream goes back to the driver
/// when nothing else waits or is due.
/// Upstream: `lane_host_lone.zig:24  pub fn reclaim`.
fn lone_reclaim(h: &Arc<LaneHost>) {
    let (resumes, min_budget) = {
        let slot = h.lone.lock().unwrap_or_else(|e| e.into_inner());
        match slot.as_ref() {
            Some(lone) => (lone.resumes, lone.min_budget),
            None => return,
        }
    };
    if !resumes {
        return; // a driver that only opens streams would prefill this one again
    }
    let job = {
        let shared = h.lock();
        let idle = shared.admitted.len() == 1
            && shared.queued.is_empty()
            && shared.filling.is_empty()
            && !lone_foreground_waiting(&shared)
            && shared.cancels.is_empty()
            && !shared.closing;
        if idle {
            Some(Arc::clone(&shared.admitted[0]))
        } else {
            None
        }
    };
    let Some(job) = job else { return };
    let detached = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        let (paused, forced, within) = match j.stream.as_ref() {
            Some(s) => (s.paused, !s.force.is_empty(), s.budget_within(min_budget as usize)),
            None => return,
        };
        // a forced close, or a reader behind, the driver would hand straight
        // back stays in the lane core
        if paused
            || forced
            || within
            || crate::lane_host_backlog::behind(h, &j)
            || !lone_takes(h, &j)
            || h.core.lock().unwrap_or_else(|e| e.into_inner()).active_count() != 1
        {
            return;
        }
        let ptr: *mut Stream<'static> = match j.stream.as_mut() {
            Some(s) => &mut **s as *mut Stream<'static>,
            None => return,
        };
        // Safety: the job owns its boxed stream and keeps it alive; detach only
        // removes the core's live-list entry and drops its round state.
        let ok = unsafe { h.core.lock().unwrap().detach(ptr) };
        if ok {
            j.lone_prefill_sent = true; // the lane core sent it
        }
        ok
    };
    if !detached {
        return;
    }
    let _ = run_lone(h, &job, true);
}

/// The hooks a lone run shares: tokens landed (the prefilled event once, then
/// the sends); and the hand-over question (arrivals, cancels, closing).
fn lone_yield(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        if crate::lane_host_backlog::behind(h, &j) {
            return true;
        }
    }
    let shared = h.lock();
    lone_foreground_waiting(&shared) || !shared.cancels.is_empty() || shared.closing
}

fn lone_prefill_yield(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        let (done, total, cached) = match j.stream.as_ref() {
            Some(s) => (
                s.fill_at
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .max(s.cached)
                    .min(s.prompt_len as u32),
                s.prompt_len as u32,
                s.cached,
            ),
            None => (0, 0, 0),
        };
        if h.reports_fill() {
            crate::lane_host_progress::chunk(&mut j, done, total, cached);
        }
    }
    lone_yield(h, job)
}

/// Send lone-driver tokens as they land; arrivals and cancellation return its
/// stream to the lane core (upstream lane_host_lone.zig:41  pub fn run).
fn run_lone(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>, resumed: bool) -> bool {
    let mut driver_slot = h.lone.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut driver) = driver_slot.take() else {
        return false;
    };
    drop(driver_slot);
    // a fresh run resets its delivered count; a reclaimed stream continues
    // from where the lane core left it
    {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        if !resumed {
            j.delivered = 0;
            j.lone_prefill_sent = false;
        }
        // its reads of the record, until its stream is torn down
        let ptr = j.recall.reader.as_mut().map(|r| r as *mut recall::Reader);
        if let Some(s) = j.stream.as_mut() {
            s.recall = ptr;
        }
    }
    let committed = {
        let h = Arc::clone(h);
        let job = Arc::clone(job);
        move || {
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            // #2349: a scoped restore the driver refused sends no fresh token.
            if refuses_handover_locked(&h, &mut j) {
                return;
            }
            if !j.lone_prefill_sent {
                j.lone_prefill_sent = true;
                lone_prefilled(&h, &mut j);
            }
            send(&mut j);
            drop(j);
            note_live(&h);
        }
    };
    let yield_now = {
        let h = Arc::clone(h);
        let job = Arc::clone(job);
        move || lone_yield(&h, &job)
    };
    let partial = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let prefill_yield = {
        let h = Arc::clone(h);
        let job = Arc::clone(job);
        let partial = Arc::clone(&partial);
        move || {
            let yielded = lone_prefill_yield(&h, &job);
            if yielded {
                partial.store(true, std::sync::atomic::Ordering::Release);
            }
            yielded
        }
    };
    let stream_ptr: *mut Stream<'static> = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        match j.stream.as_mut() {
            Some(s) => &mut **s as *mut Stream<'static>,
            None => {
                *h.lone.lock().unwrap_or_else(|e| e.into_inner()) = Some(driver);
                return false;
            }
        }
    };
    let mut committed = committed;
    let mut yield_now = yield_now;
    let mut prefill_yield = prefill_yield;
    let hooks = LoneHooks {
        committed: &mut committed,
        yield_now: &mut yield_now,
        resumed,
        prefill_yield: Some(&mut prefill_yield),
    };
    let outcome = (driver.run)(stream_ptr, hooks);
    *h.lone.lock().unwrap_or_else(|e| e.into_inner()) = Some(driver);
    let was_partial = partial.load(std::sync::atomic::Ordering::Acquire);
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    if j.handover_refused {
        if !j.lone_prefill_sent {
            j.lone_prefill_sent = true;
            emit(&mut j, Event::Prefilled(0));
        }
        let mut stats = Stats::default();
        if let Some(stream) = j.stream.as_ref() {
            take_stats(stream, &mut stats);
        }
        let stats = stats_with_prefill(stats, h, &j);
        let stats = h.recall_finished(&mut j, Reason::Failed, stats);
        let mut shared = h.lock();
        if let Some(at) = shared.admitted.iter().position(|x| Arc::ptr_eq(x, job)) {
            shared.admitted.remove(at);
        }
        drop(shared);
        h.release_lease(&mut j);
        emit_finished(h, &mut j, Reason::Failed, stats, HANDOVER_REFUSED_REASON);
        return true;
    }
    match outcome {
        Err(LoneFailure::Cancelled) => {
            if !j.lone_prefill_sent {
                j.lone_prefill_sent = true;
                emit(&mut j, Event::Prefilled(0));
            }
            let mut stats = Stats::default();
            if let Some(stream) = j.stream.as_ref() {
                take_stats(stream, &mut stats);
            }
            let (reason, message) = match h.halt_reason() {
                Some(reason) => (Reason::Failed, reason),
                None => (Reason::Cancelled, String::new()),
            };
            let stats = stats_with_prefill(stats, h, &j);
            let stats = h.recall_finished(&mut j, reason, stats);
            let mut shared = h.lock();
            if let Some(at) = shared.admitted.iter().position(|x| Arc::ptr_eq(x, job)) {
                shared.admitted.remove(at);
            }
            drop(shared);
            h.release_lease(&mut j);
            emit_finished(h, &mut j, reason, stats, &message);
            true
        }
        Err(LoneFailure::Failed(message)) => {
            if !j.lone_prefill_sent {
                j.lone_prefill_sent = true;
                emit(&mut j, Event::Prefilled(0));
            }
            let mut stats = Stats::default();
            if let Some(stream) = j.stream.as_ref() {
                take_stats(stream, &mut stats);
            }
            let stats = stats_with_prefill(stats, h, &j);
            let stats = h.recall_finished(&mut j, Reason::Failed, stats);
            let mut shared = h.lock();
            if let Some(at) = shared.admitted.iter().position(|x| Arc::ptr_eq(x, job)) {
                shared.admitted.remove(at);
            }
            drop(shared);
            h.release_lease(&mut j);
            h.failure_hook(&message);
            emit_finished(h, &mut j, Reason::Failed, stats, &message);
            true
        }
        Ok(paused) => {
            if !j.lone_prefill_sent {
                j.lone_prefill_sent = true;
                lone_prefilled(h, &mut j);
            }
            if was_partial {
                // The backend hands an unfinished prompt to the shared fill
                // queue; this host has no such queue, so it drops the job
                // (upstream lane_host_lone.zig:89's !h.core.fills()).
                let _ = paused;
                let message = "the backend cannot hand off an unfinished prompt";
                let mut stats = Stats::default();
                if let Some(stream) = j.stream.as_ref() {
                    take_stats(stream, &mut stats);
                }
                let stats = stats_with_prefill(stats, h, &j);
                let stats = h.recall_finished(&mut j, Reason::Failed, stats);
                {
                    let mut shared = h.lock();
                    if let Some(at) = shared.admitted.iter().position(|x| Arc::ptr_eq(x, job)) {
                        shared.admitted.remove(at);
                    }
                }
                h.release_lease(&mut j);
                emit_finished(h, &mut j, Reason::Failed, stats, message);
                return true;
            }
            if paused {
                // handed over: the lane core adopts the settled stream
                drop(j);
                let adopted = {
                    let mut core = h.core.lock().unwrap();
                    // Safety: the job owns the box; the core keeps the
                    // pointer until the stream finishes.
                    unsafe { core.adopt(stream_ptr) }
                };
                let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
                if let Err(e) = adopted {
                    let message = e.to_string();
                    let mut stats = Stats::default();
                    if let Some(stream) = j.stream.as_ref() {
                        take_stats(stream, &mut stats);
                    }
                    let stats = stats_with_prefill(stats, h, &j);
                    let stats = h.recall_finished(&mut j, Reason::Failed, stats);
                    let mut shared = h.lock();
                    if let Some(at) = shared.admitted.iter().position(|x| Arc::ptr_eq(x, job)) {
                        shared.admitted.remove(at);
                    }
                    drop(shared);
                    h.release_lease(&mut j);
                    emit_finished(h, &mut j, Reason::Failed, stats, &message);
                    return true;
                }
                send(&mut j);
                true
            } else {
                // the stream finished under the driver: deliver and free
                send(&mut j);
                let mut stats = Stats::default();
                let reason = j
                    .stream
                    .as_ref()
                    .map(|s| stream_reason(s.reason))
                    .unwrap_or(Reason::Stop);
                if let Some(stream) = j.stream.as_ref() {
                    take_stats(stream, &mut stats);
                }
                let mut shared = h.lock();
                if let Some(at) = shared.admitted.iter().position(|x| Arc::ptr_eq(x, job)) {
                    shared.admitted.remove(at);
                }
                drop(shared);
                let stats = stats_with_prefill(stats, h, &j);
                let stats = h.recall_finished(&mut j, reason, stats);
                j.stream.take();
                h.release_lease(&mut j);
                emit_finished(h, &mut j, reason, stats, "");
                true
            }
        }
    }
}

/// The lone admission's prefilled event (upstream lane_host.zig:377
/// prefilled — the rate, the report, the event; the lone driver's
/// committed hook calls it once).
fn lone_prefilled(h: &Arc<LaneHost>, j: &mut Job) {
    let done = std::time::Instant::now();
    let (cached, prompt_len) = {
        let stream = j.stream.as_ref().expect("the lone job's stream");
        (stream.cached, j.request.prompt.len())
    };
    if let Some(began) = j.began
        && done > began
    {
        let rate = (prompt_len - usize::try_from(cached).unwrap_or(0)) as f64
            / done.duration_since(began).as_secs_f64();
        h.st.note_prefill(rate, done);
    }
    j.prefilled = Some(done);
    reported(h, j, &**j.stream.as_ref().unwrap() as *const Stream as *mut Stream);
    if let Some(began) = j.began {
        let filled_new = prompt_len.saturating_sub(usize::try_from(cached).unwrap_or(0));
        let ns = done.duration_since(began).as_nanos() as i128;
        crate::lane_host_rows::prefilled(h, filled_new, ns);
    }
    report_prefilled(h, j, prompt_len, cached);
    crate::lane_host_progress::filled(j);
    let shown = if j.memory_snap.is_some() { 0 } else { cached };
    emit(j, Event::Prefilled(shown));
    h.recall_prompted(j); // its prompt goes in after the pass reported
}

/// The shared store's report for a filled pass, including the repeat log
/// note (`lane_host.zig:485-493`; skipped for folded-memory snapshots and
/// scoped jobs).
pub(crate) fn report_prefilled(h: &LaneHost, j: &mut Job, prompt_len: usize, cached: u32) {
    if j.request.scope != 0 || j.memory_snap.is_some() {
        return;
    }
    let Some(store) = h.cache.as_ref() else {
        return;
    };
    let mut store = store.lock().unwrap_or_else(|e| e.into_inner());
    let kept = store.counts_kept().saturating_sub(j.kept0);
    store.report(prompt_len, cached, kept, crate::rows_io::now_ns());
    let r = &j.request;
    let key = j.cache_key();
    if r.prompt_only() {
        // never kept, so a repeat of it is not worth noting
    } else if (r.images.is_empty() && (r.cache_key().is_empty() || r.salted))
        || (store.repeat_keyed() && !r.cache_key().is_empty())
    {
        store.repeat_note(key);
    }
}

/// A prompt pass reported (upstream `lane_host.zig:377  prefilled`): reports
/// its kept entry, credits the load ledger, notes the rate and rows time,
/// stores the pass's kept count, sends progress's end and the prefilled event,
/// and writes Recall's prompt. The caller holds no job lock.
pub(crate) fn prefilled(
    h: &Arc<LaneHost>,
    job: &Arc<Mutex<Job>>,
    began: Option<std::time::Instant>,
    stream_ptr: *mut Stream<'static>,
) {
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    j.cache_promise = crate::prompt_cache_reserve::Room::default();
    reported(h, &mut j, stream_ptr);
    j.fill_on.store(false, AtomicOrdering::Release);
    crate::lane_host_load::credit(h, &mut j);
    let done = std::time::Instant::now();
    let cached = j.stream.as_ref().map(|s| s.cached).unwrap_or(0);
    let prompt_len = j.request.prompt.len();
    let mut filled_ns: i128 = 0;
    if let Some(began) = began
        && done > began
    {
        let elapsed = done.duration_since(began);
        h.st.note_prefill(
            (prompt_len - cached as usize) as f64 / elapsed.as_secs_f64(),
            done,
        );
        filled_ns = elapsed.as_nanos() as i128;
    }
    if filled_ns > 0 || began.is_some() {
        crate::lane_host_rows::prefilled(h, prompt_len.saturating_sub(cached as usize), filled_ns);
    }
    j.prefilled = Some(done);
    report_prefilled(h, &mut j, prompt_len, cached);
    crate::lane_host_progress::filled(&mut j);
    let shown = if j.memory_snap.is_some() { 0 } else { cached };
    emit(&mut j, Event::Prefilled(shown));
    h.recall_prompted(&j);
}

/// Report a restored prefix or its failed copy; an untouched prefix remains
/// kept (lane_host.zig:76-83). The backend restores before its first
/// chunk, so a later keep may free it: the borrow releases here.
pub(crate) fn reported(h: &Arc<LaneHost>, j: &mut Job, stream: *mut Stream<'_>) {
    reported_ptr(h, j, Some(stream));
}

/// The end paths' report (upstream: finish's `job.reported()` at
/// lane_host.zig:260): the stream read from the job, absent a taken one.
pub(crate) fn finish_reported(h: &LaneHost, j: &mut Job) {
    let stream = j
        .stream
        .as_ref()
        .map(|s| &**s as *const Stream<'static> as *mut Stream<'static>);
    reported_ptr(h, j, stream);
}

fn reported_ptr(h: &LaneHost, j: &mut Job, stream: Option<*mut Stream<'_>>) {
    let Some(id) = j.entry.take() else {
        return;
    };
    if !j.started {
        // an admission that never started gives the borrow back (`lane_job.zig:118`)
        if let Some(store) = h.cache.as_ref() {
            let mut store = store.lock().unwrap_or_else(|e| e.into_inner());
            if j.request.scope != 0 {
                if let Some(idx) = j.scoped
                    && !store.scoped_dropped(idx)
                {
                    store.scoped_release_entry(idx, id);
                }
            } else {
                store.release_entry(id);
            }
        }
        return;
    }
    let Some(stream) = stream else {
        return;
    };
    // Safety: the stream is the job's own, live through its pass.
    unsafe {
        (*stream).reuse.saved = std::ptr::null_mut();
    }
    let (failed, cached, reuse_error) = unsafe {
        (
            (*stream).reuse_failed,
            (*stream).cached,
            (*stream).reuse_error,
        )
    };
    if failed {
        crate::lane_host_load::fell_back(h, j);
    }
    let Some(store) = h.cache.as_ref() else {
        return;
    };
    if j.request.scope != 0 {
        let Some(idx) = j.scoped else {
            return;
        };
        let mut store = store.lock().unwrap_or_else(|e| e.into_inner());
        if store.scoped_dropped(idx) {
            return;
        }
        let at = store.scoped_entry_at(idx, id);
        let prompt = j.request.prompt;
        if failed {
            let failure = reuse_error.unwrap_or(crate::prompt_cache::StoreError::RestoreRejected);
            store.scoped_resumed_with_reason(idx, id, prompt, Some(failure));
            store.scoped_mark_lost(idx);
        } else if cached == at {
            store.scoped_resumed_with_reason(idx, id, prompt, None);
        } else {
            store.scoped_release_entry(idx, id);
        }
        return;
    }
    let mut store = store.lock().unwrap_or_else(|e| e.into_inner());
    let at = store.entry_at(id);
    let prompt = j.request.prompt;
    if failed {
        let failure = reuse_error.unwrap_or(crate::prompt_cache::StoreError::RestoreRejected);
        store.resumed_with_reason(id, prompt, Some(failure));
    } else if cached == at {
        store.resumed_with_reason(id, prompt, None);
    } else {
        store.release_entry(id);
    }
}

/// The words a scoped request fails with when its handed-over state could
/// not be restored (`lane_job.zig:86  refused_reason`).
pub(crate) const HANDOVER_REFUSED_REASON: &str = "handover_not_loaded: the handed-over state failed to restore, so no fresh prefill stands in for it";

/// #2349: a scoped job whose handed-over state failed to restore. It fails;
/// a fresh prefill never stands in (`lane_job.zig:79  refusesHandover`).
pub(crate) fn refuses_handover_locked(h: &LaneHost, j: &mut Job) -> bool {
    if j.request.scope == 0
        || !j
            .stream
            .as_ref()
            .is_some_and(|s| s.reuse_failed)
    {
        return false;
    }
    j.handover_refused = true;
    if let Some(idx) = j.scoped
        && let Some(cache) = h.cache.as_ref()
    {
        cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_mark_lost(idx);
    }
    true
}

/// #2349: refuses a job whose handed-over state failed to restore, ending it
/// with the handover words (the non-fill paths: lane rounds' pieces and
/// finals, and a warm pass).
pub(crate) fn refuse_handover_job(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    let refused = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        refuses_handover_locked(h, &mut j)
    };
    if !refused {
        return false;
    }
    crate::lane_host_end::drop_job(h, job, HANDOVER_REFUSED_REASON);
    true
}

/// A scoped job's keep at a mark: its scope's own store, never the shared
/// queue (`lane_job.zig:100-107`).
pub(crate) fn scoped_keep(
    h: &Arc<LaneHost>,
    job: &Arc<Mutex<Job>>,
    stream: *mut Stream<'_>,
    at: u32,
) {
    let Some(cache) = h.cache_handle().cloned() else {
        return;
    };
    let j = job.lock().unwrap_or_else(|e| e.into_inner());
    let Some(idx) = j.scoped else {
        return;
    };
    if j.request.scope == 0 {
        return;
    }
    if j.stream.as_ref().is_some_and(|s| s.reuse_failed) {
        cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .scoped_mark_lost(idx);
        return;
    }
    let key = j.cache_key().to_vec();
    let born = j.request.born_len();
    let chunks = j.request.chunks;
    let spans: Vec<crate::cache_modes::Span> = if h.decoded_rows() {
        j.request
            .decode_spans
            .iter()
            .map(|s| [s.start, s.end])
            .collect()
    } else {
        Vec::new()
    };
    let images = crate::cache_images::from_request(j.request.images);
    let frame = j.frame;
    let mut store = cache.lock().unwrap_or_else(|e| e.into_inner());
    let _ = store.scoped_keep_born_frame(
        idx,
        &key,
        born,
        at,
        stream as *mut core::ffi::c_void,
        chunks,
        &spans,
        &images,
        frame,
    );
}

pub(crate) fn admit_one(h: &Arc<LaneHost>) -> bool {
    // Upstream admissions (lane_host_admit.zig:13 pick + lane_host.zig:380
    // takeJob): pressure, flushes, disk read-ahead, prefix waits, priority
    // aging and pool/ledger room all decide here; the batched many path waits
    // on the shared fill queue (`batches` is false today).
    if crate::lane_host_admit::batches(h) {
        return false;
    }
    let job = match crate::lane_host_admit::take_job(h) {
        crate::lane_host_admit::Taken::None => return false,
        crate::lane_host_admit::Taken::Failed => return true,
        crate::lane_host_admit::Taken::Job(job) => job,
    };
    // A background warm pass waits for a quiet engine before its first chunk
    // (lane_host.zig:411 setup).
    let warm_wait = {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        j.request.background && j.request.max_tokens == 0
    };
    if warm_wait && h.warm_quiet_ns() > 0 && !crate::lane_host_warm::quiet(h, &job) {
        crate::lane_host_end::cancel(h, &job);
        return true;
    }
    if !crate::lane_stream::open(h, &job) {
        return true;
    }
    let (max_tokens, ptr) = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        let max_tokens = j.request.max_tokens;
        let ptr = match j.stream.as_mut() {
            Some(s) => &mut **s as *mut Stream<'static>,
            None => return true,
        };
        (max_tokens, ptr)
    };
    // A warm pass on a warm_turns engine: the backend prefills, the cache keeps
    // its end (lane_host.zig:415 launch's lane_host_warm.pass).
    if max_tokens == 0 && h.info.warm_turns {
        return crate::lane_host_warm::pass(h, &job);
    }
    // An idle backend driver takes a lone drafted request (upstream
    // lane_host.zig:370's loneFits → runLone); the rest go to the core.
    if lone_fits(h, &job) {
        crate::lane_host_load::calling(h, &job);
        return run_lone(h, &job, false);
    }
    // A stepped backend fills by chunks through the shared fill queue
    // (upstream `launch`'s `h.core.fills()` adds the job to `h.filling`).
    let fills = h.core.lock().unwrap_or_else(|e| e.into_inner()).fills();
    if fills {
        // Its kept state goes back to the store until its first call, so none
        // is pinned meanwhile (`lane_job.zig:126  lending`).
        crate::lane_host_kept_state::lending(h, &job);
        h.lock().filling.push(Arc::clone(&job));
        return true;
    }
    crate::lane_host_load::calling(h, &job);
    let reports_fill = h.reports_fill();
    let result = {
        let mut core = h.core.lock().unwrap();
        let progress_host = Arc::clone(h);
        let progress_job = Arc::clone(&job);
        let mut progress = move |done: u32, total: u32, cached: u32| {
            let mut j = progress_job.lock().unwrap();
            if reports_fill {
                crate::lane_host_progress::chunk(&mut j, done, total, cached);
            }
            crate::lane_host_load::progress_with(&progress_host, &mut j, reports_fill);
        };
        // Safety: the job owns the box and outlives the core's live-list entry;
        // deliver/cancel drop it only after the core has released the stream.
        unsafe { core.add_stream_with(ptr, &mut progress) }
    };
    // The pass reports (lane_host.zig:384's reported at prefilled): the
    // restored prefix's copy stands or failed. The job lock re-taken.
    let mut j = job.lock().unwrap();
    let began = j.began;
    reported(h, &mut j, ptr);
    match result {
        Ok(()) => {
            if crate::lane_host::refuses_handover_locked(h, &mut j) {
                drop(j);
                crate::lane_host_end::drop_job(
                    h,
                    &job,
                    crate::lane_host::HANDOVER_REFUSED_REASON,
                );
                return true;
            }
            // Upstream: prefilled() (lane_host.zig:377) — the rate and the
            // prefilled event after the admission's prompt pass.
            j.fill_on.store(false, AtomicOrdering::Release);
            crate::lane_host_load::credit(h, &mut j);
            let done = std::time::Instant::now();
            let cached = j.stream.as_ref().map(|s| s.cached).unwrap_or(0) as usize;
            let prompt_len = j.request.prompt.len();
            let mut filled_ns: i128 = 0;
            if let Some(began) = began
                && done > began
            {
                let elapsed = done.duration_since(began);
                h.st.note_prefill(
                    (prompt_len - cached) as f64 / elapsed.as_secs_f64(),
                    done,
                );
                filled_ns = elapsed.as_nanos() as i128;
            }
            if filled_ns > 0 || began.is_some() {
                crate::lane_host_rows::prefilled(
                    h,
                    prompt_len.saturating_sub(cached),
                    filled_ns,
                );
            }
            j.prefilled = Some(done);
            let prefilled = j.stream.as_ref().map(|s| s.cached).unwrap_or(0);
            report_prefilled(h, &mut j, prompt_len, prefilled);
            let shown = if j.memory_snap.is_some() { 0 } else { prefilled };
            emit(&mut j, Event::Prefilled(shown));
            h.recall_prompted(&j);
            let finished_now = j.stream.as_ref().map(|s| s.finished).unwrap_or(true);
            drop(j);
            if finished_now {
                // The core released it during admission; the job delivers its
                // tokens and finishes. Leave admitted before the event (and
                // without the job guard: readers lock shared then job).
                {
                    let mut shared = h.lock();
                    if let Some(at) = shared.admitted.iter().position(|x| Arc::ptr_eq(x, &job)) {
                        shared.admitted.remove(at);
                    }
                }
                let mut j = job.lock().unwrap();
                send(&mut j);
                let mut stats = Stats::default();
                if let Some(stream) = j.stream.as_ref() {
                    take_stats(stream, &mut stats);
                }
                let reason = Reason::Stop;
                let stats = stats_with_prefill(stats, h, &j);
                let stats = h.recall_finished(&mut j, reason, stats);
                j.stream.take();
                h.release_lease(&mut j);
                emit_finished(h, &mut j, reason, stats, "");
            }
        }
        Err(e) => {
            crate::lane_host_load::ended(&mut j);
            if matches!(e, crate::Error::LaneMemory) {
                j.stream = None;
                drop(j);
                // A lane's memory is not free yet: the job goes back to the
                // queue's front and runs once a lane ends (lane_host.zig:447).
                crate::lane_host_end::requeue(h, &job);
                return true;
            }
            if matches!(e, crate::Error::MemoryRestoreFailed) && j.memory_snap.is_some() {
                j.stream = None;
                drop(j);
                // A folded-memory prefix its backend could not restore: the
                // job runs its own prompt without memory (`lane_host_end
                // .dropFailed` -> `unfold`).
                crate::lane_host_end::unfold(h, &job);
                return true;
            }
            let cancelled = matches!(e, crate::Error::Cancelled);
            let (reason, message) = if cancelled {
                match h.halt_reason() {
                    // upstream `LaneHost.cancel` (lane_host.zig:524): a pass
                    // cancelled by a halt fails with the halt's reason
                    Some(reason) => (Reason::Failed, reason),
                    None => (Reason::Cancelled, e.to_string()),
                }
            } else {
                (Reason::Failed, e.to_string())
            };
            if !cancelled {
                crate::lane_host_load::failed(
                    h,
                    crate::lane_host_load::Failure::BackendPrompt,
                );
                h.failure_hook(&message);
            }
            drop(j);
            {
                let mut shared = h.lock();
                if let Some(at) = shared.admitted.iter().position(|x| Arc::ptr_eq(x, &job)) {
                    shared.admitted.remove(at);
                }
            }
            // Upstream `failedPass`'s dropFailed/drop discards a started
            // stream (backend release) before finishing; a cancel already
            // released it inside the core, so only the host drops the box.
            crate::lane_host_end::finish_job(h, &job, reason, &message, !cancelled);
        }
    }
    true
}

/// Upstream: `send` (lane_host.zig:235) — the tokens a stream's rounds committed
/// since the last delivery, their logprob rows first.
fn send(j: &mut Job) {
    let Some(stream) = j.stream.as_ref() else { return };
    let emitted = stream.emitted();
    if emitted.len() > j.delivered {
        if stream.logprobs.is_some() {
            let rows = &stream.rows[j.rows_delivered..emitted.len()];
            let rows: &[tensorfold_engine::LogprobRow] = unsafe { std::mem::transmute(rows) };
            if let Some(sink) = j.sink.as_mut() {
                sink.event(j.id, Event::Logprobs(rows));
            }
        }
        let tokens: &[u32] = unsafe { std::mem::transmute(&emitted[j.delivered..]) };
        let n = tokens.len();
        if let Some(sink) = j.sink.as_mut() {
            sink.event(j.id, Event::Tokens(tokens));
        }
        j.delivered = emitted.len();
        j.rows_delivered = emitted.len();
        j.decoded_mark = Some(n as u64);
    }
}

impl LaneHost {
    /// The record later requests draft from and add to, set once before the
    /// server takes requests.
    ///
    /// Upstream: `lane_host_recall.zig:15  pub fn attach`.
    pub fn attach_recall(&self, store: Arc<Mutex<recall_store::Store>>) {
        *self.recall.lock().unwrap() = Some(store);
    }

    fn recall_store(&self) -> Option<Arc<Mutex<recall_store::Store>>> {
        self.recall.lock().unwrap().clone()
    }

    /// A drafted request's reader of the record (false: no record, a request
    /// that drafts nothing, a salted or scoped one).
    ///
    /// Upstream: `lane_host_recall.zig:20  pub fn reader`.
    pub(crate) fn recall_reader(&self, job: &mut Job) -> bool {
        let Some(store) = self.recall_store() else { return false };
        if !job.request.drafts || job.request.salted || job.request.scope != 0 {
            return false;
        }
        let shared = store.lock().unwrap().shared.clone();
        job.recall.reader = Some(recall::Reader::new(shared));
        job.recall.reading = true;
        true
    }

    /// Its prompt and reply go in unless it is a background pass, an untaught,
    /// prompt-only (no reply) or salted request.
    ///
    /// Upstream: `lane_host_recall.zig:25  fn writes`.
    fn recall_writes(job: &Job) -> bool {
        // embedding and readout requests are not ported: none is prompt-only here
        job.request.scope == 0
            && !job.request.background
            && !job.request.untaught
            && !job.request.salted
    }

    /// The prompt pass ended: what came before its resume point an earlier
    /// request read already.
    ///
    /// Upstream: `lane_host_recall.zig:35  pub fn prompted`.
    fn recall_prompted(&self, job: &Job) {
        let Some(store) = self.recall_store() else { return };
        if Self::recall_writes(job) {
            let cached = job.stream.as_ref().map_or(0, |s| s.cached);
            store.lock().unwrap().read_prompt(job.request.prompt, cached);
        }
    }

    /// The stream ended: its reply goes in after its prompt's tail; `stats`
    /// with its reader's counters for the reply.
    ///
    /// Upstream: `lane_host_recall.zig:42  pub fn finished`.
    pub(crate) fn recall_finished(&self, job: &mut Job, reason: Reason, stats: Stats) -> Stats {
        let mut told = stats;
        let Some(store) = self.recall_store() else { return told };
        if reason != Reason::Failed && Self::recall_writes(job) {
            let prompt = job.request.prompt.to_vec();
            let reply = job.stream.as_ref().map(|s| s.emitted().to_vec()).unwrap_or_default();
            store.lock().unwrap().read_reply(&prompt, &reply);
        }
        if job.recall.reading
            && let Some(r) = &job.recall.reader
        {
            told.telemetry_json = r.telemetry();
        }
        told
    }

    /// A job whose stream is torn down frees its reader.
    ///
    /// Upstream: `lane_host_recall.zig:53  pub fn release`.
    pub(crate) fn recall_release(job: &mut Job) {
        if !job.recall.reading {
            return;
        }
        job.recall.reader = None;
        job.recall.reading = false;
    }
}

impl Job {
    /// Record first admission once and clear its wait
    /// (`lane_job.zig:62  pub fn noteAdmission`).
    pub(crate) fn note_admission(&mut self, now: i128) {
        self.wait_reason = tensorfold_core::wait_reason::Wait::EngineBusy;
        if self.admitted_ns.is_none() {
            self.admitted_ns = Some(now);
        }
    }

    /// The words the cache names this request's states by
    /// (`lane_job.zig:68  pub fn cacheKey`).
    pub(crate) fn cache_key(&self) -> &[u32] {
        if self.key.is_empty() {
            self.request.cache_key()
        } else {
            &self.key
        }
    }

    /// Whether a stream's kept state is restored or refused (or none was
    /// offered): its lookup can be reported (`lane_job.zig:151  restoreSettled`).
    pub(crate) fn restore_settled(&self) -> bool {
        self.stream.as_ref().is_none_or(|s| {
            s.reuse.saved.is_null() || s.reuse_failed || s.cached > 0
        })
    }

    fn decoded_mark(&mut self) -> Option<(std::time::Instant, u64)> {
        self.decoded_mark.take().map(|n| (std::time::Instant::now(), n))
    }
}

/// Upstream: `deliver` (lane_host.zig:246) — send, then true once the stream
/// finished (its job frees).
pub(crate) fn deliver(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    let mut j = job.lock().unwrap();
    let first_decode = j.delivered == 0;
    send(&mut j);
    if let Some((at, n)) = j.decoded_mark() {
        h.st.note_decoded(n, at);
        crate::lane_host_load::decoded(h, n as usize, first_decode);
    }
    let finished = j.stream.as_ref().map(|s| s.finished).unwrap_or(true);
    if !finished {
        return false;
    }
    drop(j);
    h.planner_left(Arc::as_ptr(job) as usize);
    // The finishing job leaves the host's lists before its event fires
    // (upstream lane_host.zig:297-310 remove then finish); take the shared
    // lock without the job guard (status/load readers lock shared then job).
    {
        let mut shared = h.lock();
        if let Some(at) = shared.admitted.iter().position(|x| Arc::ptr_eq(x, job)) {
            shared.admitted.remove(at);
        }
    }
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    finish_reported(h, &mut j);
    let mut stats = Stats::default();
    let reason = match j.stream.as_ref() {
        Some(stream) => {
            take_stats(stream, &mut stats);
            stream_reason(stream.reason)
        }
        None => Reason::Stop,
    };
    let stats = stats_with_prefill(stats, h, &j);
    // Upstream finish (lane_host.zig:327): its reply goes into Recall and its
    // stats carry the reader's counters. The stream is still present here so
    // its emitted tokens are the reply.
    let stats = h.recall_finished(&mut j, reason, stats);
    j.stream.take();
    h.release_lease(&mut j);
    emit_finished(h, &mut j, reason, stats, "");
    true
}

pub(crate) fn stream_reason(r: StreamReason) -> Reason {
    match r {
        StreamReason::None | StreamReason::Stop => Reason::Stop,
        StreamReason::Length => Reason::Length,
        StreamReason::Cancelled => Reason::Cancelled,
        StreamReason::Error => Reason::Failed,
    }
}

/// The stream's stats, as the finished event reports them (lane_host.zig:263).
pub(crate) fn take_stats(stream: &Stream<'_>, stats: &mut Stats) {
    stats.rounds = stream.rounds;
    stats.drafted = stream.drafted;
    stats.accepted = stream.accepted;
    stats.min_rows = stream.min_rows;
    stats.loop_period = stream.loop_period;
}

/// Add the finished reply's prompt-cache reason: the host cache's lookup
/// reason when the host keeps states, else the backend's begun why
/// (`lane_host.zig:326`).
pub(crate) fn stats_with_prefill(stats: Stats, h: &LaneHost, j: &Job) -> Stats {
    let mut stats = stats;
    if let Some(stream) = j.stream.as_ref() {
        stats.prompt_cache = crate::cache_why_event::finished(
            h.cache.is_some(),
            j.why,
            stream.cache_why,
            stream.cached,
        );
    }
    stats.memory_version = j.memory_version;
    if let (Some(began), Some(done)) = (j.began, j.prefilled.or(j.began)) {
        if done > began {
            stats.prefill_seconds = Some(done.duration_since(began).as_secs_f64());
        }
    }
    // Upstream lane_host.zig:328: submission to first admission.
    if let Some(at) = j.admitted_ns {
        stats.queued_seconds = (at - j.submitted) as f64 / 1e9;
    }
    stats
}

pub(crate) fn emit(j: &mut Job, event: Event<'static>) {
    if let Some(sink) = j.sink.as_mut() {
        sink.event(j.id, event);
    }
}

pub(crate) fn emit_finished(
    h: &LaneHost,
    j: &mut Job,
    reason: Reason,
    stats: Stats,
    message: &str,
) {
    crate::lane_host_load::ended(j);
    emit(
        j,
        Event::Finished(Finished {
            reason,
            stats,
            message: message.to_string(),
            failure_code: if reason == Reason::Failed && j.handover_refused {
                Some(tensorfold_engine::FailureCode::HandoverNotLoaded)
            } else {
                None
            },
        }),
    );
    // The finished event was the last: the request and sink drop now (ADR-016).
    j.sink = None;
    // Its prefix wait, if any, ends with the job (a queued job cancelled or
    // failed releases its leader handle here).
    j.prefix = crate::lane_host_prefix::Waiting::default();
    // Its Recall reader goes with its stream (lane_host_recall.zig:53).
    LaneHost::recall_release(j);
    // Folded memory (`lane_host.zig:339-346`): its snapshot is dropped once
    // and its owned prefix cleared.
    if let Some((saved, at)) = j.memory_snap.take() {
        h.drop_snap_parts(saved, at);
    }
    j.memory_prompt.clear();
    // #2349: its handover scope's store reference goes with the job
    // (lane_host.zig:322).
    if let Some(idx) = j.scoped.take()
        && let Some(cache) = h.cache.as_ref()
    {
        cache.lock().unwrap_or_else(|e| e.into_inner()).scoped_release(idx);
    }
}

/// Upstream: `noteLive` (lane_host.zig:469) — the live streams' token counts.
pub(crate) fn note_live(h: &LaneHost) {
    let jobs: Vec<Arc<Mutex<Job>>> = h.lock().admitted.clone();
    let mut tokens: Vec<u32> = Vec::with_capacity(jobs.len());
    let mut generated: u64 = 0;
    for job in jobs {
        let j = job.lock().unwrap();
        if let Some(stream) = j.stream.as_ref() {
            tokens.push(stream.context.len() as u32);
            generated += stream.emitted().len() as u64;
        }
    }
    h.st.note_live(tokens, generated);
}

/// Upstream: `haltAll` (lane_halt.zig:17) — between rounds, every request
/// queued, filling or running fails with `reason` (its stream discarded).
pub(crate) fn halt_all(h: &LaneHost, reason: &str) {
    let (queued, jobs) = {
        let mut shared = h.lock();
        let queued = std::mem::take(&mut shared.queued);
        let jobs = std::mem::take(&mut shared.admitted);
        shared.filling.clear();
        (queued, jobs)
    };
    note_live(h); // empty before any terminal job or stream is deinitialized
    let (running, waiting) = (jobs.len(), queued.len());
    if running + waiting > 0 {
        eprintln!(
            "lane host: stopping at a round boundary: {running} running and {waiting} queued request(s) end ({reason})"
        );
    }
    for job in jobs {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        h.release_lease(&mut j);
        finish_reported(h, &mut j);
        let mut stats = Stats::default();
        if let Some(stream) = j.stream.take() {
            let ptr: *mut Stream<'static> = Box::into_raw(stream);
            // Safety: the engine thread is between rounds here; discard
            // releases the backend's caches, then the box frees.
            unsafe {
                if !(*ptr).finished {
                    h.core.lock().unwrap().discard(ptr);
                }
                take_stats(&*ptr, &mut stats);
                drop(Box::from_raw(ptr));
            }
        }
        let stats = h.recall_finished(&mut j, Reason::Failed, stats);
        emit_finished(h, &mut j, Reason::Failed, stats, reason);
    }
    for job in queued {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        h.release_lease(&mut j);
        finish_reported(h, &mut j);
        emit_finished(h, &mut j, Reason::Failed, Stats::default(), reason);
    }
}

/// Whether every queued request waits for another fill's cut or its disk
/// state's read (upstream `lane_host_admit.zig:48  pub fn holds`).
fn queues_hold(h: &LaneHost, shared: &Shared) -> bool {
    if shared.queued.is_empty() {
        return false;
    }
    if crate::lane_host_fetch::holds(h, &shared.queued)
        || crate::lane_host_prefix::holds(shared)
    {
        return true;
    }
    crate::lane_host_admit::holds_locked(h, shared)
}

#[cfg(test)]
#[path = "lane_host_recall_test.rs"]
mod lane_host_recall_test;
#[cfg(test)]
#[path = "lane_host_lone_test.rs"]
mod lane_host_lone_test;
#[cfg(test)]
#[path = "lane_host_score_test.rs"]
mod lane_host_score_test;
#[cfg(test)]
#[path = "lane_host_halt_test.rs"]
mod lane_host_halt_test;
#[cfg(test)]
#[path = "lane_host_prefix_test.rs"]
mod lane_host_prefix_test;

#[cfg(test)]
mod engine_tests {
    //! Upstream `core/lane_host_test.zig` (314 lines): host memory
    //! reporting, the backend's refusal words, the core's own tokens in
    //! order with the cancel walks, and the learn queue. The host's core
    //! borrows are the port's leaked 'static discipline (the tests leak
    //! the config, the fake and the clock, upstream's test-scoped
    //! allocator frames living as long here).

    use super::*;
    use crate::stream::Spec;
    use crate::fake::{self, Fake};
    use crate::backend::FixedClock;
    use crate::config::{Config, Model};
    use tensorfold_engine::event::{Event, Reason};
    use tensorfold_engine::engine::{EventSink, Info, Memory};
    use tensorfold_engine::learn::{LearnEvent, LearnRequest, LearnReport, Learner, LearnerStep, LearnSink};
    use tensorfold_engine::request::Request;
    use tensorfold_engine::Sampling;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::sync::Mutex;

    /// The lanes Engine over the fake backend and the fixed clock, leaked
    /// for the host's 'static core (upstream's test-scoped core). The
    /// fake's pointer comes back too: upstream's `target.backend()` hands
    /// the core a value aliasing the Fake, whose fields the test keeps
    /// mutating (the prefill hooks and counts) — the port's erased-pointer
    /// aliasing carries the same shape, each alias used alone.
    #[allow(clippy::mut_from_ref)]
    fn core_with(
        model: Model<'static>,
        max_rows: u32,
        max_draft: u32,
        fake_setup: impl FnOnce(&mut Fake),
    ) -> (Core<'static>, *mut Fake) {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(&model, max_rows, max_draft).expect("the pinned shape"),
        ));
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        fake_setup(fake);
        let fake_ptr: *mut Fake = fake;
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, fake, clock);
        (core, fake_ptr)
    }

    /// A request's 'static prompt (the queue's copy owns its words).
    fn leaked(prompt: &[u32]) -> &'static [u32] {
        Box::leak(Vec::from(prompt).into_boxed_slice())
    }

    /// The finished box: tokens, the reason and the message, waited on
    /// the test's thread (upstream's Box with its mutex; the port's
    /// inner is shared so the sink and the waiter see one box).
    #[derive(Clone)]
    struct ReplyBox {
        inner: std::sync::Arc<Mutex<ReplyInner>>,
    }

    struct ReplyInner {
        tokens: Vec<u32>,
        done: Option<Reason>,
        message: String,
    }

    impl ReplyBox {
        fn new() -> ReplyBox {
            ReplyBox {
                inner: std::sync::Arc::new(Mutex::new(ReplyInner {
                    tokens: Vec::new(),
                    done: None,
                    message: String::new(),
                })),
            }
        }


    }

    impl EventSink for ReplyBox {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            let mut g = self.inner.lock().unwrap();
            match e {
                Event::Tokens(t) => g.tokens.extend_from_slice(t),
                Event::Finished(f) => {
                    g.done = Some(f.reason);
                    g.message = f.message;
                }
                _ => {}
            }
        }
    }

    fn wait_reason(b: &ReplyBox) -> Reason {
        loop {
            let g = b.inner.lock().unwrap();
            if let Some(r) = g.done {
                return r;
            }
            drop(g);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn leaky_request(prompt: &[u32], max_tokens: u32, sampling: Option<Sampling>) -> Box<Request<'static>> {
        Box::new(Request {
            prompt: leaked(prompt),
            max_tokens,
            sampling,
            ..Request::default()
        })
    }

    #[test]
    fn a_lane_host_reports_its_backends_memory_counts_and_none_without_them() {
        // upstream lane_host_test.zig:13's test
        let (core, _fake) = core_with(Model::default(), 1, 0, |_| {});
        let info = Info {
            lanes: 1,
            ..Info::default()
        };
        let resets = std::sync::Arc::new(AtomicU32::new(0));
        let host = LaneHost::new(core, info);
        assert!(host.memory(false).is_none());
        let r = std::sync::Arc::clone(&resets);
        let host = host
            .with_memory(move |reset_peak| {
                if reset_peak {
                    r.fetch_add(1, Ordering::SeqCst);
                }
                Some(Memory {
                    active: 5,
                    cache: 0,
                    peak: if reset_peak { 5 } else { 9 },
                    pinned: 0,
                    limit: None,
                })
            })
            .start();
        assert_eq!(host.memory(false).expect("the counts").peak, 9);
        assert_eq!(host.memory(true).expect("the counts").peak, 5);
        assert_eq!(resets.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_request_the_backend_refuses_fails_alone_in_the_backends_words() {
        // upstream lane_host_test.zig:39's test — the port's Explain is
        // the failure message the backend's error text carries
        // (engine.rs:154's fold), so the words are the backend's own.
        let (core, _fake) = core_with(
            Model {
                exact_width: 8,
                gpu_tokens: true,
                hidden_rows: true,
                ..Model::default()
            },
            8,
            7,
            |f| f.refuse_sampled = true,
        );
        let info = Info {
            lanes: 2,
            ..Info::default()
        };
        let host = LaneHost::new(core, info).start();
        let plain = ReplyBox::new();
        let sampled = ReplyBox::new();
        let prompt = [2u32, 7, 1, 8];
        let greedy = leaky_request(&prompt, 64, None);
        let keyed_sampling = Sampling {
            seed: 3,
            temperature: 0.7,
            top_k: 5,
            ..Sampling::default()
        };
        let keyed = leaky_request(&prompt, 64, Some(keyed_sampling));
        host.submit(1, greedy, Box::new(plain.clone())).expect("the queue");
        host.submit(2, keyed, Box::new(sampled.clone())).expect("the queue");
        assert_eq!(wait_reason(&sampled), Reason::Failed);
        assert_eq!(
            sampled.inner.lock().unwrap().message,
            "sampling refused" // the backend's words
        );
        assert_eq!(wait_reason(&plain), Reason::Length);
        assert_eq!(plain.inner.lock().unwrap().tokens.len(), 64);
    }

    #[test]
    fn a_lane_host_serves_the_cores_own_tokens_in_order_and_cancels_between_rounds() {
        // upstream lane_host_test.zig:99's test
        let (core, fake) = core_with(
            Model {
                exact_width: 8,
                gpu_tokens: true,
                hidden_rows: true,
                ..Model::default()
            },
            8,
            7,
            |_| {},
        );
        let info = Info {
            lanes: 2,
            ..Info::default()
        };
        let host = std::sync::Arc::new(LaneHost::new(core, info).start());
        // the core's own tokens, in order, to length
        let box_ = ReplyBox::new();
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let request = leaky_request(&prompt, 24, None);
        host.submit(1, request, Box::new(box_.clone()))
            .expect("the queue");
        assert_eq!(wait_reason(&box_), Reason::Length);
        let mut history = prompt.to_vec();
        for t in &box_.inner.lock().unwrap().tokens {
            let want = fake::next(&history, None, history.len() as u64);
            assert_eq!(want, *t);
            history.push(*t);
        }
        assert_eq!(box_.inner.lock().unwrap().tokens.len(), 24);

        // a cancel between rounds
        let gone = ReplyBox::new();
        let long = leaky_request(&prompt, 100_000, None);
        host.submit(2, long, Box::new(gone.clone()))
            .expect("the queue");
        host.cancel(2);
        assert_eq!(wait_reason(&gone), Reason::Cancelled);

        // a cancel mid-prefill: the hook cancels at chunk 2, the job ends
        // cancelled and its lane releases (upstream's CancelPrefill — the
        // port's shared id cell is upstream's mutable `prefill_cancel.id`)
        let chunked_prompt = [8u32, 6, 7, 5, 3, 0, 9, 2, 1, 4];
        let chunked = ReplyBox::new();
        let hook_host = std::sync::Arc::clone(&host);
        let cancel_id = std::sync::Arc::new(AtomicU64::new(3));
        // SAFETY: the fake's pointer is the core's own backend (the
        // aliasing note at core_with), used alone while the walks idle
        let f = unsafe { &mut *fake };
        f.prefill_chunks = 10;
        f.prefill_count = 0;
        let hook_ids = std::sync::Arc::clone(&cancel_id);
        f.prefill_hook = Some(Box::new(move |chunk| {
            if chunk == 2 {
                hook_host.cancel(hook_ids.load(Ordering::SeqCst));
            }
        }));
        let chunked_request = leaky_request(&chunked_prompt, 1, None);
        host.submit(3, chunked_request, Box::new(chunked.clone()))
            .expect("the queue");
        assert_eq!(wait_reason(&chunked), Reason::Cancelled);
        assert!(f.prefill_count <= 3);
        assert_eq!(f.lanes_count(), 0); // its lane released

        // the lone driver's prompt pass (the core's opening first),
        // cancelled the same way: the driver's hook fires mid-chunks, the
        // hand-over question reports the cancel, and the driver returns
        // Cancelled (upstream's Lone.run's error.NotCancelled with the
        // host reading the cancel — the port's driver contract reports it
        // itself, lane_host.rs's LoneFailure note)
        let lone = ReplyBox::new();
        f.prefill_count = 0;
        cancel_id.store(4, Ordering::SeqCst); // upstream's prefill_cancel.id = 4
        // the raw fake rides the Send wrapper (the port's erased-pointer
        // discipline; the pointer targets the leaked fake); the walk is a
        // named fn so the closure moves the whole wrapper into it — the
        // disjoint capture would otherwise take the raw pointer field out
        // of the Send contract (the toy_cluster Follower's note)
        #[derive(Clone, Copy)]
        struct FakePtr(*mut Fake);
        unsafe impl Send for FakePtr {}
        fn lone_walk(
            fp: FakePtr,
            s: *mut Stream<'static>,
            hooks: LoneHooks<'_>,
        ) -> LoneOutcome {
            // SAFETY: the host's stream pointer, the lone run's own
            let f = unsafe { &mut *fp.0 };
            // SAFETY: the opening walks the fake's own prefill; the hook
            // above cancels the job mid-chunks — the backend's own
            // Error::Cancelled is the port's cancel shape, the driver
            // reports it (upstream's host reads the error's kind)
            let be: &mut dyn crate::backend::Backend = f;
            unsafe {
                be.opening(s).map_err(|e| match e {
                    crate::Error::Cancelled => LoneFailure::Cancelled,
                    other => LoneFailure::Failed(other.to_string()),
                })?
            };
            if (hooks.yield_now)() {
                return Err(LoneFailure::Cancelled);
            }
            Err(LoneFailure::Failed("not cancelled".into()))
        }
        let fp = FakePtr(fake);
        host.set_lone(LoneDriver {
            sampled: false,
            plain: false,
            logprobs: false,
            structures: false,
            images: true,
            min_budget: 0,
            resumes: false,
            run: Box::new(move |s, hooks| lone_walk(fp, s, hooks)),
        });
        let lone_request = leaky_request(&chunked_prompt, 1, None);
        host.submit(4, lone_request, Box::new(lone.clone()))
            .expect("the queue");
        assert_eq!(wait_reason(&lone), Reason::Cancelled);
        assert!(f.prefill_count <= 3);
        assert_eq!(f.lanes_count(), 0);
    }

    /// Port-added: an audit queued through the lane host reaches the
    /// learner as an owned audit whose shared peaks and completion flag
    /// update the waiting caller, and a stale host refuses audits until a
    /// step clears it (upstream `lane_host_learn.zig` lines 13-14, 43).
    #[test]
    fn audit_forwarding_writes_the_callers_peaks_and_stale_refuses_audits() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use tensorfold_engine::pocket_audit::{OwnedAudit, Peak, Peaks, Probe, Request as AuditRequest};

        #[derive(Clone, Default)]
        struct AuditState {
            begun: Arc<AtomicUsize>,
            audit: Arc<Mutex<Option<OwnedAudit>>>,
            stale: Arc<AtomicBool>,
        }
        struct AuditLearner {
            state: AuditState,
            done: bool,
        }
        impl Learner for AuditLearner {
            fn read_only_audit(&self) -> bool {
                true
            }
            fn begin(&mut self, lesson: &OwnedLesson) -> Result<(), String> {
                self.state.begun.fetch_add(1, Ordering::AcqRel);
                let Some(audit) = &lesson.audit else {
                    return Err("no audit".into());
                };
                audit.validate().map_err(|e| e.to_string())?;
                *self.state.audit.lock().unwrap() = Some(audit.clone());
                self.done = false;
                Ok(())
            }
            fn step(&mut self) -> LearnerStep {
                let guard = self.state.audit.lock().unwrap();
                let Some(audit) = guard.as_ref() else {
                    return LearnerStep {
                        done: true,
                        ..LearnerStep::default()
                    };
                };
                if audit.probe_only {
                    if let Some(done) = &audit.completed {
                        done.store(true, Ordering::Release);
                    }
                    self.done = true;
                    return LearnerStep {
                        done: true,
                        stale: self.state.stale.load(Ordering::Acquire),
                        ..LearnerStep::default()
                    };
                }
                let probes = audit.probes.len();
                let neurons = audit.neurons.len();
                for p in 0..probes {
                    for n in 0..neurons {
                        audit.set_peak(
                            p,
                            n,
                            Peak {
                                activation: 1.0,
                                row: (p * neurons + n) as u32,
                            },
                        );
                    }
                }
                if let Some(done) = &audit.completed {
                    done.store(true, Ordering::Release);
                }
                self.done = true;
                LearnerStep {
                    done: true,
                    stale: self.state.stale.load(Ordering::Acquire),
                    ..LearnerStep::default()
                }
            }
            fn abort(&mut self) {
                self.done = true;
            }
        }

        let model = Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        };
        let neuron = tensorfold_engine::learn::Neuron {
            layer: 1,
            neuron: 2,
            key: tensorfold_engine::learn::NeuronKey::Reply,
        };
        let ids = [3u32, 4, 5];
        let probes = [Probe { ids: &ids }];
        let peaks = Peaks::zeros(1);
        let completed = Arc::new(AtomicBool::new(false));
        let audit = AuditRequest {
            completed: Some(&completed),
            neurons: &[neuron],
            probes: &probes,
            peaks: &peaks,
            ..AuditRequest::default()
        };
        let request = LearnRequest {
            audit: Some(&audit),
            ..LearnRequest::default()
        };

        let state = AuditState::default();
        let (core, _fake) = core_with(model, 8, 7, |_| {});
        let host = LaneHost::new(
            core,
            Info {
                lanes: 1,
                ..Info::default()
            },
        )
        .with_learner(Box::new(AuditLearner {
            state: state.clone(),
            done: false,
        }))
        .start();
        let box_ = LearnBox::new();
        let mut sink = box_.clone();
        host.learn(&request, &mut sink).expect("the audit queue");
        box_.wait();
        {
            let g = box_.inner.lock().unwrap();
            assert_eq!(g.tags, ["done"]);
            assert_eq!(g.messages, [""]);
        }
        assert_eq!(state.begun.load(Ordering::Acquire), 1);
        let seen = state.audit.lock().unwrap().clone().expect("audit seen");
        assert_eq!(seen.neurons, vec![neuron]);
        assert_eq!(seen.probes, vec![vec![3, 4, 5]]);
        assert!(completed.load(Ordering::Acquire));
        assert_eq!(peaks.snapshot()[0].row, 0);
        assert_eq!(peaks.snapshot()[0].activation, 1.0);

        // once a step reports stale, a new audit is refused Busy and a
        // non-audit request is refused Stale on submit.
        state.stale.store(true, Ordering::Release);
        let again = LearnBox::new();
        let mut again_sink = again.clone();
        host.learn(&request, &mut again_sink)
            .expect("the queue");
        again.wait();
        // the first step of this lesson has not run yet: wait for the
        // engine thread to report stale through the done event, then a
        // fresh audit is refused Busy.
        for _ in 0..2000 {
            if host.stale.load(Ordering::Acquire) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(host.stale.load(Ordering::Acquire));
        let refused = LearnBox::new();
        let mut refused_sink = refused.clone();
        assert_eq!(
            host.learn(&request, &mut refused_sink),
            Err(tensorfold_engine::learn::LearnError::Busy)
        );
        let reply = ReplyBox::new();
        assert_eq!(
            host.submit(99, leaky_request(&[1, 2, 3], 2, None), Box::new(reply.clone())),
            Err(tensorfold_engine::engine::SubmitError::Stale)
        );
        host.stop();

        // a lesson already queued when the host turns stale answers done
        // with AuditUnresolved without beginning the learner
        state.stale.store(true, Ordering::Release);
        let (core, _fake) = core_with(model, 8, 7, |_| {});
        let host = Arc::new(
            LaneHost::new(
                core,
                Info {
                    lanes: 1,
                    ..Info::default()
                },
            )
            .with_learner(Box::new(AuditLearner {
                state: state.clone(),
                done: false,
            })),
        );
        let queued = LearnBox::new();
        let mut queued_sink = queued.clone();
        host.learn(&request, &mut queued_sink)
            .expect("the queue before stale");
        host.stale.store(true, Ordering::Release);
        let before = state.begun.load(Ordering::Acquire);
        learn_step(&host);
        let g = queued.inner.lock().unwrap();
        assert_eq!(g.tags, ["done"]);
        assert_eq!(g.messages, ["AuditUnresolved"]);
        assert_eq!(state.begun.load(Ordering::Acquire), before);
    }

    /// A learner that takes `total` steps over a lesson, then reports it
    /// learned in that many (upstream lane_host_test.zig:207's
    /// FakeLearner — the port's LearnerStep.report carries the events
    /// where upstream's adapter emits them itself).
    struct FakeLearner {
        total: u32,
        steps: u32,
        examples: usize,
    }

    impl FakeLearner {
        fn new() -> FakeLearner {
            FakeLearner {
                total: 3,
                steps: 0,
                examples: 0,
            }
        }
    }

    impl Learner for FakeLearner {
        fn begin(&mut self, lesson: &OwnedLesson) -> Result<(), String> {
            self.steps = 0;
            self.total = 3;
            self.examples = lesson.train.len();
            Ok(())
        }

        fn step(&mut self) -> LearnerStep {
            self.steps += 1;
            if self.steps < self.total {
                return LearnerStep {
                    done: false,
                    changed: false,
                    stale: false,
                    report: None,
                };
            }
            LearnerStep {
                done: true,
                changed: true,
                stale: false,
                report: Some(LearnReport::Learned {
                    recalled: true,
                    steps: self.steps,
                    loss: 0.5,
                }),
            }
        }

        fn abort(&mut self) {}
    }

    /// Learn events as tags, read on the test's thread once `done` arrives
    /// (upstream lane_host_test.zig:232's LearnBox).
    #[derive(Clone)]
    struct LearnBox {
        inner: std::sync::Arc<Mutex<LearnInner>>,
    }

    #[derive(Default)]
    struct LearnInner {
        tags: Vec<&'static str>,
        messages: Vec<String>,
        steps: u32,
        done: bool,
    }

    impl LearnSink for LearnBox {
        fn event(&mut self, e: LearnEvent<'_>) {
            let mut g = self.inner.lock().unwrap();
            match e {
                LearnEvent::Learned { steps, .. } => {
                    g.tags.push("learned");
                    g.steps = steps;
                }
                LearnEvent::Done { message, .. } => {
                    g.tags.push("done");
                    g.messages.push(message.to_string());
                    g.done = true;
                }
                LearnEvent::Progress(_) => {}
            }
        }
    }

    impl LearnBox {
        fn new() -> LearnBox {
            LearnBox {
                inner: std::sync::Arc::new(Mutex::new(LearnInner::default())),
            }
        }

        fn wait(&self) {
            loop {
                let g = self.inner.lock().unwrap();
                if g.done {
                    return;
                }
                drop(g);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }

    #[test]
    fn a_learn_request_steps_while_the_engine_idles_its_events_in_order_a_host_without_a_learner_refuses() {
        // upstream lane_host_test.zig:270's test — the bare host never
        // starts (its walk is the refusal alone), so the port's second
        // core stands in for upstream's shared one
        let model = Model {
            exact_width: 8,
            gpu_tokens: true,
            hidden_rows: true,
            ..Model::default()
        };
        let (bare_core, _bare_fake) = core_with(model, 8, 7, |_| {});
        let bare = LaneHost::new(bare_core, Info::default());
        let ids: &'static [u32] = leaked(&[1, 2, 3]);
        let learn: &'static LearnRequest<'static> = Box::leak(Box::new(LearnRequest {
            train: Box::leak(
                vec![tensorfold_engine::learn::Example {
                    ids,
                    start: 2,
                    ..tensorfold_engine::learn::Example::default()
                }]
                .into_boxed_slice(),
            ),
            ..LearnRequest::default()
        }));
        let refused = LearnBox::new();
        let mut sink = refused.clone();
        assert!(matches!(
            bare.learn(learn, &mut sink),
            Err(tensorfold_engine::learn::LearnError::Unsupported)
        ));

        let (core, _fake) = core_with(model, 8, 7, |_| {});
        let info = Info {
            lanes: 2,
            ..Info::default()
        };
        let host = LaneHost::new(core, info)
            .with_learner(Box::new(FakeLearner::new()))
            .start();
        let box_ = LearnBox::new();
        let mut sink = box_.clone();
        host.learn(learn, &mut sink).expect("the queue");
        box_.wait();
        let g = box_.inner.lock().unwrap();
        assert_eq!(g.tags, ["learned", "done"]);
        assert_eq!(g.steps, 3);
        drop(g);

        // a learn while a request runs: the request still finishes, the
        // lesson steps when the engine idles again
        let replies = ReplyBox::new();
        let prompt = [3u32, 1, 4, 1, 5];
        let request = leaky_request(&prompt, 8, None);
        let again = LearnBox::new();
        let mut again_sink = again.clone();
        host.learn(learn, &mut again_sink).expect("the queue");
        host.submit(9, request, Box::new(replies.clone()))
            .expect("the queue");
        again.wait();
        assert_eq!(wait_reason(&replies), Reason::Length);
    }

    /// A prompt fill reports its rows forward only, and its end once
    /// (lane_host_progress.zig:5-20).
    #[test]
    fn the_prompt_progress_never_counts_back_and_ends_once() {
        let mut j = Job {
            id: 0,
            request: Box::new(Request {
                return_progress: true,
                ..Request::default()
            }),
            sink: None,
            stream: Some(Box::new(Stream::init(Spec::new("p", &[1, 2, 3, 4], 8)))),
            delivered: 0,
            rows_delivered: 0,
            began: None,
            prefilled: None,
            decoded_mark: None,
            entry: None,
            marks: Vec::new(),
            reached: 0,
            prefix: crate::lane_host_prefix::Waiting::default(),
            kept0: 0,
            started: false,
            lone_prefill_sent: false,
            progress_rows: 0,
            recall: RecallSlot::default(),
            fetch: crate::lane_host_fetch::Ticket::default(),
            backlog: crate::lane_host_backlog::Watch::default(),
            lease: tensorfold_core::kv_ledger::Lease::default(),
            fill_began: false,
            fill_wait: 0,
            fill_on: AtomicBool::new(false),
            load: crate::lane_host_load::Pass::default(),
            fell_back: false,
            wait_reason: tensorfold_core::wait_reason::Wait::EngineBusy,
            submitted: 0,
            admitted_ns: None,
            fill_lent_ns: 0.0,
            seq: 0,
            waits_since: None,
            lent: None,
            cache_promise: crate::prompt_cache_reserve::Room::default(),
            request_gen: 0,
            frame: 0,
            key: Vec::new(),
            memory_snap: None,
            memory_prompt: Vec::new(),
            memory_refused: false,
            memory_version: None,
            scoped: None,
            handover_refused: false,
            why: crate::why::Why::default(),
        };
        crate::lane_host_progress::chunk(&mut j, 2, 4, 0);
        assert_eq!(j.progress_rows, 2);
        // never back
        crate::lane_host_progress::chunk(&mut j, 1, 4, 0);
        assert_eq!(j.progress_rows, 2);
        // clamped to the prompt
        crate::lane_host_progress::chunk(&mut j, 9, 4, 0);
        assert_eq!(j.progress_rows, 4);
        // the end is not sent again
        crate::lane_host_progress::filled(&mut j);
        assert_eq!(j.progress_rows, 4);
        // a fresh fill ends at the whole prompt
        j.progress_rows = 1;
        crate::lane_host_progress::filled(&mut j);
        assert_eq!(j.progress_rows, 4);
        // without return_progress nothing is reported
        j.request.return_progress = false;
        j.progress_rows = 0;
        crate::lane_host_progress::chunk(&mut j, 2, 4, 0);
        assert_eq!(j.progress_rows, 0);
    }
    #[test]
    fn a_prompted_pass_writes_the_recall_record_and_a_finish_carries_its_telemetry() {
        let (core, _fake) = core_with(Model::default(), 1, 0, |_| {});
        let h = LaneHost::new(core, Info::default());
        let root = std::env::temp_dir().join(format!("tf-lane-recall-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = Arc::new(Mutex::new(
            recall_store::Store::open(
                recall_store::Identity { digest: [1; 32], vocab: 5000, name: "m".into() },
                recall_store::Options::new(root.join("recall").to_string_lossy(), 1 << 20),
            )
            .unwrap(),
        ));
        h.attach_recall(store.clone());
        let prompt: Vec<u32> = (1..=8).collect();
        let mut j = Job {
            id: 1,
            request: Box::new(Request { prompt: leaked(&prompt), drafts: true, ..Request::default() }),
            sink: None,
            stream: Some(Box::new(Stream::init(Spec::new("p", leaked(&prompt), 8)))),
            delivered: 0,
            rows_delivered: 0,
            began: None,
            prefilled: None,
            decoded_mark: None,
            entry: None,
            marks: Vec::new(),
            reached: 0,
            prefix: crate::lane_host_prefix::Waiting::default(),
            kept0: 0,
            started: true,
            lone_prefill_sent: false,
            progress_rows: 0,
            recall: RecallSlot::default(),
            fetch: crate::lane_host_fetch::Ticket::default(),
            backlog: crate::lane_host_backlog::Watch::default(),
            lease: tensorfold_core::kv_ledger::Lease::default(),
            fill_began: false,
            fill_wait: 0,
            fill_on: AtomicBool::new(false),
            load: crate::lane_host_load::Pass::default(),
            fell_back: false,
            wait_reason: tensorfold_core::wait_reason::Wait::EngineBusy,
            submitted: 0,
            admitted_ns: None,
            fill_lent_ns: 0.0,
            seq: 0,
            waits_since: None,
            lent: None,
            cache_promise: crate::prompt_cache_reserve::Room::default(),
            request_gen: 0,
            frame: 0,
            key: Vec::new(),
            memory_snap: None,
            memory_prompt: Vec::new(),
            memory_refused: false,
            memory_version: None,
            scoped: None,
            handover_refused: false,
            why: crate::why::Why::default(),
        };
        assert!(h.recall_reader(&mut j));
        h.recall_prompted(&j);
        assert!(store.lock().unwrap().shared.lock().record.held() > 0);
        // a finished pass carries its reader's counters
        let stats = h.recall_finished(&mut j, Reason::Stop, Stats::default());
        assert!(stats.telemetry_json.contains("\"recall\""), "{}", stats.telemetry_json);
        LaneHost::recall_release(&mut j);
        assert!(!j.recall.reading);
        let _ = std::fs::remove_dir_all(&root);
    }

}
