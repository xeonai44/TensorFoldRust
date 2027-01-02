//! One serialized native worker owns request lifetimes, prompt chunk
//! boundaries and cancellation between calls.
//!
//! Port of `zig/src/core/serial_host.zig` (379 lines) — the serial
//! reference host over the engine crate's api and the lane host's prompt
//! cache. The driver rides the port's trait (upstream's vtable); the
//! keepalive hook is Metal-only upstream and stays with the Metal engine
//! tranche.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::cache_modes;
use crate::prompt_cache::{Plan, Store};
use crate::stream::Reason as StreamReason;

pub use tensorfold_engine::Id;
pub use tensorfold_engine::engine::Status;
pub use tensorfold_engine::event::{Event, Reason, Stats};
pub use tensorfold_engine::request::Request;

/// A drafted round's tokens at most: a widest window's rows (its drafts and
/// the bonus) (upstream serial_host.zig:6  max_round).
pub const MAX_ROUND: usize = 128;

/// The family's callbacks (upstream serial_host.zig:9  Driver — the
/// port's trait).
pub trait Driver: Send {
    fn info(&self) -> tensorfold_engine::engine::Info;
    fn reset(&mut self) -> Result<(), String>;
    fn prompt_chunk(&mut self, ids: &[u32], last: bool) -> Result<(), String>;
    fn draw(
        &mut self,
        sampling: Option<tensorfold_engine::sampling::Sampling>,
    ) -> Result<u32, String>;
    fn advance(&mut self, token: u32) -> Result<(), String>;
    /// Receives true remaining request tokens and returns one complete
    /// round of at most `max_round` tokens (None: plain rounds only).
    fn draft_batch(&mut self, _remaining: u32, _eos: &[u32]) -> Result<Option<Batch>, String> {
        Ok(None)
    }
    /// Whether `draft_batch` is attached (upstream's `?*const fn` null
    /// check; the port's capability flag).
    fn has_drafts(&self) -> bool {
        false
    }
    /// The family's own bridge: the host's typed walk reaches its driver
    /// through it (upstream's vtable members the serial host's locks
    /// guard; the downcast is the port's shape for the same).
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
    /// Called once before a drafted request's first batch with its prompt,
    /// token budget and stop tokens (None: none).
    fn draft_begin(
        &mut self,
        _prompt: &[u32],
        _max_tokens: u32,
        _eos: &[u32],
    ) -> Result<(), String> {
        Ok(())
    }
    /// A prompt chunk with decoded rows' arithmetic (Request.decode_spans);
    /// set: finished replies are kept too (None: the prompt walk only).
    fn decode_chunk(&mut self, _ids: &[u32], _last: bool) -> Result<(), String> {
        Err("the driver has no decode-chunk walk".into())
    }
    /// Tokens the driver's state has consumed, for checking a reply's state
    /// before it is kept (None: replies are never kept).
    fn fed(&mut self) -> Option<u64> {
        None
    }
}

/// One drafted round (upstream serial_host.zig:6  Batch).
#[derive(Debug, Default, Clone)]
pub struct Batch {
    pub tokens: Vec<u32>,
    pub stats: Stats,
}

struct Job {
    id: Id,
    request: Request<'static>,
    sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
}

/// A queued serial request's cache-lookup facts, protected from eviction
/// while the running request looks up, reserves or keeps states (upstream
/// `lane_cache_queue.zig:61`'s queued-job snapshot scope).
struct QueuedPrefix {
    salt: Option<u64>,
    key: Vec<u32>,
    chunks: &'static [u32],
    spans: Vec<[u32; 2]>,
}

/// A stream-like view of a serial request for host cache hooks. Upstream's
/// Qwen27 `enableCache` hooks take `*lanes.Stream`
/// (`qwen27_served.zig:109-120`, `qwen27_slots.zig:443`); the serial host
/// keeps its jobs as `Request`s, so the bounded host view carries the fields
/// those hooks read without fabricating a lane `Stream`.
pub struct CacheView<'a> {
    pub prompt: &'a [u32],
    /// `prompt` followed by the reply tokens (prompt-only: just `prompt`).
    pub context: &'a [u32],
    pub chunks: &'a [u32],
    pub decode_spans: &'a [[u32; 2]],
    pub key: &'a [u32],
    pub history_len: u32,
    pub max_new: u32,
    pub marks: &'a [u32],
    pub finished: bool,
    pub failed: bool,
    pub reason: StreamReason,
    /// `Request.salted`: a salted stream never uses standing slot state
    /// (`qwen27_resume.zig:5 plain`).
    pub salted: bool,
    pub generation: u64,
}

/// The optional prompt-cache hooks a family wires into the serial host
/// (`serial_host.zig`'s cache hooks; upstream Qwen27 arms them from
/// `qwen27_served.zig:524-525` and the slot release guard at
/// `qwen27_slots.zig:443`). Every method's default does nothing and returns
/// `false`, leaving the host's plain cache path in charge.
pub trait CacheHooks<F: Snapshots + Send + Sync + 'static>: Send {
    /// The unplanned checkpoint row for a prompt pass opening at `at`
    /// (`qwen27_slots.zig:63`, `qwen27_resume.zig:188 cachePoint`); 0: none.
    fn checkpoint_point(
        &mut self,
        _store: &Store<F>,
        _view: &CacheView<'_>,
        _at: usize,
        _chunk: usize,
    ) -> u32 {
        0
    }

    /// Admit a landed checkpoint (`qwen27_served.zig:115 Host.checkpoint`):
    /// true when the pass should keep the state at `at`.
    fn checkpoint(&mut self, _store: &mut Store<F>, _view: &CacheView<'_>, _at: u32) -> bool {
        false
    }

    /// Keep a cleanly finished reply (`qwen27_served.zig:109 Host.keepReply`):
    /// true when the hook handled keeping (the host then skips its plain
    /// reply keep).
    fn keep_reply(&mut self, _store: &mut Store<F>, _view: &CacheView<'_>, _stands: u32) -> bool {
        false
    }

    /// The slot release hook (`qwen27_slots.zig:443`): true when the hook
    /// handled the release decision.
    fn release(&mut self, _store: &mut Store<F>, _view: &CacheView<'_>, _stands: u32) -> bool {
        false
    }
}

/// The serialized host (upstream serial_host.zig:32  Host).
pub struct Host<F: Snapshots + Send + Sync + 'static> {
    driver: Mutex<Box<dyn Driver + Send>>,
    /// The prompt cache, when the family arms one (upstream's `?*pc.Store`;
    /// the worker thread's walks share it through the lock).
    cache: Option<Mutex<Store<F>>>,
    /// The family's optional cache hooks (Qwen27 wires `enableCache`'s
    /// keep/checkpoint/release hooks here).
    hooks: Option<Mutex<Box<dyn CacheHooks<F> + Send>>>,
    queue: Mutex<Queue>,
    wake: Condvar,
    closing: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

struct Queue {
    queued: VecDeque<Job>,
    running: Option<Id>,
    canceled: bool,
    prompt_count: u32,
    generated_count: u32,
    prefill_rate: f64,
    decode_rate: f64,
}

/// The cache's snapshots (the family's save/restore over the runner —
/// the prompt cache's own trait).
pub use crate::prompt_cache::Snapshots;

impl<F: crate::prompt_cache::Snapshots + Send + Sync + 'static> Host<F> {
    /// The worker's start (upstream serial_host.zig:47  init; the
    /// context/prefill gate rides the driver's info).
    pub fn init(
        driver: Box<dyn Driver + Send>,
        cache: Option<Store<F>>,
    ) -> Result<Arc<Host<F>>, String> {
        Self::init_with_hooks(driver, cache, None)
    }

    /// `init` with the family's cache hooks attached (upstream Qwen27's
    /// `enableCache` installs keep/checkpoint/release hooks only when the
    /// store is armed, `qwen27_served.zig:517-525`).
    pub fn init_with_hooks(
        driver: Box<dyn Driver + Send>,
        cache: Option<Store<F>>,
        hooks: Option<Box<dyn CacheHooks<F> + Send>>,
    ) -> Result<Arc<Host<F>>, String> {
        let info = driver.info();
        if info.context_window == 0 || info.prefill_step == 0 {
            return Err("BadDriver".into());
        }
        let host = Arc::new(Host {
            driver: Mutex::new(driver),
            cache: cache.map(Mutex::new),
            hooks: hooks.map(Mutex::new),
            queue: Mutex::new(Queue {
                queued: VecDeque::new(),
                running: None,
                canceled: false,
                prompt_count: 0,
                generated_count: 0,
                prefill_rate: 0.0,
                decode_rate: 0.0,
            }),
            wake: Condvar::new(),
            closing: Arc::new(AtomicBool::new(false)),
            thread: None,
        });
        let worker = Arc::clone(&host);
        let thread = std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(move || worker.work())
            .map_err(|_| "the worker's thread refused".to_string())?;
        // Safety of the write: init's only alias write before Arc shares.
        let host = Arc::into_raw(host) as *mut Host<F>;
        unsafe {
            (*host).thread = Some(thread);
        }
        // Safety: reconstructed from the raw pointer it came from.
        Ok(unsafe { Arc::from_raw(host) })
    }

    /// The engine a server drives (upstream serial_host.zig:54  engine —
    /// the port's Host is the engine; the server calls the methods).
    pub fn submit(
        &self,
        id: Id,
        request: Request<'static>,
        sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
    ) -> Result<(), tensorfold_engine::engine::SubmitError> {
        let spans: Vec<[u32; 2]> = request
            .decode_spans
            .iter()
            .map(|s| [s.start, s.end])
            .collect();
        cache_modes::validate(&spans)
            .map_err(|_| tensorfold_engine::engine::SubmitError::InvalidSpans)?;
        let mut queue = self.queue.lock().unwrap();
        if self.closing.load(Ordering::SeqCst) {
            return Err(tensorfold_engine::engine::SubmitError::Closed);
        }
        if queue.queued.len() >= 256 {
            return Err(tensorfold_engine::engine::SubmitError::Busy);
        }
        let mut at = queue.queued.len();
        if !request.background {
            while at > 0 && queue.queued[at - 1].request.background {
                at -= 1;
            }
        }
        queue.queued.insert(at, Job { id, request, sink });
        self.wake.notify_one();
        Ok(())
    }

    /// Ends a request between rounds; its finished (cancelled) still
    /// arrives (upstream serial_host.zig:113  cancel).
    /// Whether nothing runs or waits (the draft attach's busy gate,
    /// upstream qwen27_host.zig:187's running/queued/closing check).
    pub fn idle(&self) -> bool {
        let q = self.queue.lock().unwrap();
        !self.closing.load(Ordering::SeqCst) && q.running.is_none() && q.queued.is_empty()
    }

    /// The family's typed walk over its driver, under the driver's lock
    /// (upstream's `h.serial.mutex.lockUncancelable` around the vtable's
    /// own members).
    pub fn on_driver<E>(
        &self,
        f: impl FnOnce(&mut (dyn Driver + Send)) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut d = self.driver.lock().unwrap();
        f(d.as_mut())
    }

    pub fn cancel(&self, id: Id) {
        let mut queue = self.queue.lock().unwrap();
        if let Some(at) = queue.queued.iter().position(|job| job.id == id) {
            let mut job = queue.queued.remove(at).unwrap();
            drop(queue);
            Self::finish(&mut job, Reason::Cancelled, Stats::default(), "");
            return;
        }
        if queue.running == Some(id) {
            queue.canceled = true;
        }
    }

    /// Live status (upstream serial_host.zig:126  status).
    /// Close the host: the worker drains the queue and exits (upstream
    /// serial_host.zig:96 deinit's stop — the flag, the wake; the port's
    /// worker joins when its Arc count falls, the process's exit joining).
    /// A rows disk tier attached to the store flushes its pending writes here
    /// (`lane_host_rows.zig:110 flush` / `Store::rows_flush`).
    pub fn stop(&self) {
        self.closing.store(true, Ordering::SeqCst);
        if let Some(cache) = &self.cache {
            let mut store = cache.lock().unwrap_or_else(|e| e.into_inner());
            let _ = store.rows_flush(crate::rows_io::now_ns() + crate::lane_host_rows::STOP_NS);
        }
        self.wake.notify_all();
    }

    /// The queued serial requests the cache can look up: untaught,
    /// prompt-only, prompt-logprobs, scoped and media requests never use the
    /// store's states (as `open_plan` skips them).
    fn queued_prefixes(&self) -> Vec<QueuedPrefix> {
        let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        queue
            .queued
            .iter()
            .filter_map(|job| {
                let r = &job.request;
                if r.untaught
                    || r.prompt_only()
                    || r.prompt_logprobs.is_some()
                    || r.scope != 0
                    || !r.images.is_empty()
                    || !r.audios.is_empty()
                {
                    return None;
                }
                Some(QueuedPrefix {
                    salt: r.cache_salt(),
                    key: r.cache_key().to_vec(),
                    chunks: r.chunks,
                    spans: r.decode_spans.iter().map(|s| [s.start, s.end]).collect(),
                })
            })
            .collect()
    }

    /// An exact reservation guard protecting each queued job's deepest usable
    /// kept prefix, including a shorter fork (`lane_cache_queue.zig:167
    /// extends` / `Snapshot.protect`). `None` when no queued job matches a
    /// live kept state.
    fn queue_guard(
        store: &Store<F>,
        prefixes: &[QueuedPrefix],
    ) -> Option<crate::prompt_cache_reserve::Guard> {
        let mut ids: Vec<u64> = Vec::new();
        for prefix in prefixes {
            if prefix.key.is_empty() {
                continue;
            }
            let mut best: Option<(u32, u64)> = None;
            for e in store.entries() {
                if e.expired
                    || e.salt != prefix.salt
                    || e.at == 0
                    || e.at as usize >= prefix.key.len()
                    || e.tokens.is_empty()
                    || e.tokens.len() > prefix.key.len()
                    || !store.usable(e.at, prefix.chunks)
                    || !crate::cache_modes::equal(&e.decode_spans, &prefix.spans, e.at)
                {
                    continue;
                }
                if e.tokens[..] != prefix.key[..e.tokens.len()] {
                    continue;
                }
                if best.is_none_or(|(at, _)| e.at > at) {
                    best = Some((e.at, e.id));
                }
            }
            if let Some((_, id)) = best
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
        if ids.is_empty() {
            return None;
        }
        Some(crate::prompt_cache_reserve::Guard {
            needed: std::sync::Arc::new(move |e: &crate::prompt_cache::Entry| ids.contains(&e.id)),
            exact: true,
            promised: crate::prompt_cache_reserve::Room::default(),
            promise: None,
        })
    }

    /// Keep a state while protecting queued serial jobs' kept prefixes from
    /// eviction (`lane_cache_queue.zig`'s Snapshot guard around `keepAt`).
    fn keep_guarded(
        &self,
        store: &mut Store<F>,
        prompt: &[u32],
        at: u32,
        chunks: &[u32],
        spans: &[[u32; 2]],
    ) -> bool {
        let prefixes = self.queued_prefixes();
        let previous = store.reservation_guard.take();
        if let Some(guard) = Self::queue_guard(store, &prefixes) {
            store.reservation_guard = Some(guard);
        }
        let kept = store.keep(prompt, at, std::ptr::null_mut(), chunks, spans);
        store.reservation_guard = previous;
        kept
    }

    /// The driver's info with plain_only folded (upstream
    /// serial_host.zig:80-84 info — no draft batch, no drafting).
    pub fn info(&self) -> tensorfold_engine::engine::Info {
        let mut i = self.driver.lock().unwrap().info();
        i.plain_only = !self.driver.lock().unwrap().has_drafts();
        i
    }

    pub fn status(&self, stream_tokens: &mut [u32]) -> Status {
        let queue = self.queue.lock().unwrap();
        let live = queue.running.is_some();
        if live && !stream_tokens.is_empty() {
            stream_tokens[0] = queue.prompt_count + queue.generated_count;
        }
        Status {
            running: live as u32,
            waiting: queue.queued.len() as u32,
            streams: if live && !stream_tokens.is_empty() {
                1
            } else {
                0
            },
            generation_tokens: queue.generated_count as u64,
            prefill_tokens_per_second: queue.prefill_rate,
            decode_tokens_per_second: queue.decode_rate,
            preemptions: None,
            warming: false,
            ..Status::default()
        }
    }

    fn emit(job: &mut Job, event: Event<'_>) {
        job.sink.event(job.id, event);
    }

    fn finish(job: &mut Job, reason: Reason, stats: Stats, message: &str) {
        Self::emit(
            job,
            Event::Finished(tensorfold_engine::event::Finished {
                reason,
                stats,
                message: message.to_string(),
                failure_code: None,
            }),
        );
    }

    fn stop_requested(queue: &Queue, closing: &Arc<AtomicBool>) -> bool {
        closing.load(Ordering::SeqCst) || queue.canceled
    }

    fn work(self: &Arc<Self>) {
        loop {
            let mut job = {
                let mut queue = self.queue.lock().unwrap();
                while queue.queued.is_empty() && !self.closing.load(Ordering::SeqCst) {
                    let (guard, _timeout) = self
                        .wake
                        .wait_timeout(queue, std::time::Duration::from_millis(100))
                        .unwrap();
                    queue = guard;
                }
                if self.closing.load(Ordering::SeqCst) {
                    while let Some(mut job) = queue.queued.pop_front() {
                        drop(queue);
                        Self::finish(&mut job, Reason::Cancelled, Stats::default(), "");
                        queue = self.queue.lock().unwrap();
                    }
                    return;
                }
                let job = queue.queued.pop_front().unwrap();
                queue.running = Some(job.id);
                queue.canceled = false;
                queue.prompt_count = 0;
                queue.generated_count = 0;
                job
            };
            if let Err(err) = self.serve(&mut job) {
                self.release_request(&job, &[], true, false, StreamReason::Error);
                Self::finish(&mut job, Reason::Failed, Stats::default(), &err);
            }
            // the finished job's counters clear with its run (upstream
            // serial_host.zig:138-142's finish walk — the running id's
            // prompt and generated counts go with it)
            {
                let mut queue = self.queue.lock().unwrap();
                if queue.running == Some(job.id) {
                    queue.running = None;
                    queue.prompt_count = 0;
                    queue.generated_count = 0;
                }
            }
            // A rows disk tier advances between serial requests
            // (`lane_host_rows.zig`'s engine-thread round step).
            if let Some(cache) = &self.cache {
                let mut store = cache.lock().unwrap_or_else(|e| e.into_inner());
                if store.disk.is_some() {
                    let _ = store.rows_step(crate::rows_slice::ROUND_SLICE_NS);
                }
            }
        }
    }

    /// One request's walk (upstream serial_host.zig:180  serve).
    fn serve(self: &Arc<Self>, job: &mut Job) -> Result<(), String> {
        let request_len = job.request.prompt.len();
        let max_tokens = job.request.max_tokens;
        if request_len == 0
            || (request_len + max_tokens as usize) as u64
                > u64::from(self.driver.lock().unwrap().info().context_window)
        {
            return Err("ContextFull".into());
        }
        if job.request.call.is_some()
            || job.request.structure.is_some()
            || job.request.think_budget != 0
            || job.request.loop_guard
        {
            return Err("UnsupportedRequest".into());
        }
        let decode_spans: Vec<[u32; 2]> = job
            .request
            .decode_spans
            .iter()
            .map(|s| [s.start, s.end])
            .collect();
        let plan = self.open_plan(job, &decode_spans);
        // the cache's beginRewind rides the family's Snapshots; the driver's
        // own cache hook carries it (the port's Store borrows its rules)
        let start = Instant::now();
        let mut first: u32 = plan.from;
        if first == 0 {
            // no kept prefix: the driver's own reset, every request's
            // independent state (upstream serial_host.zig:194)
            self.driver.lock().unwrap().reset()?;
        }
        let step = self.driver.lock().unwrap().info().prefill_step.max(1);
        // An unplanned checkpoint candidate is fixed when the pass opens
        // (qwen27_slots.zig:63 cachePoint) and cuts the chunk like a mark.
        let checkpoint = self.checkpoint_candidate(
            job,
            &decode_spans,
            &plan.marks,
            first as usize,
            step as usize,
        );
        let mut kept = 0u64;
        let warm = max_tokens == 0; // a prompt-only pass: its state is kept where it ends
        while (first as usize) < request_len {
            {
                let queue = self.queue.lock().unwrap();
                if Self::stop_requested(&queue, &self.closing) {
                    drop(queue);
                    self.release_request(job, &[], false, false, StreamReason::Cancelled);
                    Self::finish(job, Reason::Cancelled, Stats::default(), "");
                    return Ok(());
                }
            }
            if warm && job.request.background && first > plan.from && self.foreground_queued() {
                break; // yields, keeping what it prefilled
            }
            let mut end = (request_len as u32)
                .min(first + self.driver.lock().unwrap().info().prefill_step.max(1));
            for &cut in job.request.chunks {
                if cut > first && cut < end {
                    end = cut;
                }
            }
            for &mark in &plan.marks {
                if mark > first && mark < end {
                    end = mark;
                }
            }
            if checkpoint > first && checkpoint < end {
                end = checkpoint;
            }
            let mut decoded = false;
            for span in &decode_spans {
                for &cut in span {
                    if cut > first && cut < end {
                        end = cut;
                    }
                }
                decoded = decoded || (first >= span[0] && first < span[1]);
            }
            let last = end as usize == request_len;
            if decoded {
                self.driver
                    .lock()
                    .unwrap()
                    .decode_chunk(&job.request.prompt[first as usize..end as usize], last)?;
            } else {
                self.driver
                    .lock()
                    .unwrap()
                    .prompt_chunk(&job.request.prompt[first as usize..end as usize], last)?;
            }
            first = end;
            if let Some(store) = &self.cache {
                let mut store = store.lock().unwrap();
                let mut kept_now = false;
                if plan.marks.contains(&first)
                    && self.keep_guarded(
                        &mut store,
                        job.request.prompt,
                        first,
                        job.request.chunks,
                        &decode_spans,
                    )
                {
                    kept_now = true;
                }
                if checkpoint != 0 && first == checkpoint {
                    let fired = match &self.hooks {
                        Some(hooks) => {
                            let generation = store.request_gen();
                            let view = CacheView {
                                prompt: job.request.prompt,
                                context: job.request.prompt,
                                chunks: job.request.chunks,
                                decode_spans: &decode_spans,
                                key: if job.request.cache_key.is_empty() {
                                    &[]
                                } else {
                                    job.request.cache_key
                                },
                                history_len: job.request.history_len,
                                max_new: job.request.max_tokens,
                                marks: &plan.marks,
                                finished: false,
                                failed: false,
                                reason: StreamReason::None,
                                salted: job.request.salted,
                                generation,
                            };
                            hooks.lock().unwrap().checkpoint(&mut store, &view, first)
                        }
                        None => false,
                    };
                    if fired
                        && self.keep_guarded(
                            &mut store,
                            job.request.prompt,
                            first,
                            job.request.chunks,
                            &decode_spans,
                        )
                    {
                        kept_now = true;
                    }
                }
                if kept_now {
                    kept += 1;
                }
            }
            {
                let mut queue = self.queue.lock().unwrap();
                queue.prompt_count = first;
            }
        }
        {
            let queue = self.queue.lock().unwrap();
            if Self::stop_requested(&queue, &self.closing) {
                drop(queue);
                self.release_request(job, &[], false, false, StreamReason::Cancelled);
                Self::finish(job, Reason::Cancelled, Stats::default(), "");
                return Ok(());
            }
        }
        let prefill_ns = start.elapsed().as_nanos() as u64;
        {
            let mut queue = self.queue.lock().unwrap();
            queue.prefill_rate = (first - plan.from) as f64 * 1e9 / prefill_ns.max(1) as f64;
        }
        if warm {
            if let Some(store) = &self.cache {
                let mut store = store.lock().unwrap();
                if first > plan.from
                    && self.keep_guarded(
                        &mut store,
                        job.request.prompt,
                        first,
                        job.request.chunks,
                        &decode_spans,
                    )
                {
                    kept += 1;
                }
            }
        }
        // upstream's one log line after a prompt pass (the port's Store
        // carries the counts; the log rides the server wiring)
        let _ = (plan.from, kept);
        Self::emit(job, Event::Prefilled(plan.from));
        if warm {
            let reason = if first as usize == request_len {
                Reason::Length
            } else {
                Reason::Cancelled
            };
            Self::finish(
                job,
                reason,
                Stats {
                    prefill_seconds: Some(prefill_ns as f64 / 1e9),
                    ..Stats::default()
                },
                "",
            );
            return Ok(());
        }
        let drafted = self.driver.lock().unwrap().has_drafts() && self.drafts_enabled(job);
        if drafted {
            return self.serve_drafted(job, prefill_ns);
        }
        let mut emitted: Vec<u32> = Vec::new();
        let draw_start = Instant::now();
        for i in 0..max_tokens as usize {
            {
                let queue = self.queue.lock().unwrap();
                if Self::stop_requested(&queue, &self.closing) {
                    drop(queue);
                    self.release_request(job, &emitted, false, false, StreamReason::Cancelled);
                    Self::finish(
                        job,
                        Reason::Cancelled,
                        Stats {
                            rounds: i as u64,
                            min_rows: 1,
                            prefill_seconds: Some(prefill_ns as f64 / 1e9),
                            ..Stats::default()
                        },
                        "",
                    );
                    return Ok(());
                }
            }
            let token = self.driver.lock().unwrap().draw(job.request.sampling)?;
            emitted.push(token);
            Self::emit(job, Event::Tokens(&[token]));
            {
                let mut queue = self.queue.lock().unwrap();
                queue.generated_count += 1;
            }
            let stop = job.request.eos.contains(&token)
                || job
                    .request
                    .stop
                    .as_deref_mut()
                    .is_some_and(|check| check.should_stop(&emitted));
            if stop || i + 1 == max_tokens as usize {
                let ns = draw_start.elapsed().as_nanos() as u64;
                {
                    let mut queue = self.queue.lock().unwrap();
                    queue.decode_rate = (i + 1) as f64 * 1e9 / ns.max(1) as f64;
                }
                let stream_reason = if stop {
                    StreamReason::Stop
                } else {
                    StreamReason::Length
                };
                self.finish_reply(job, &emitted, stream_reason);
                Self::finish(
                    job,
                    if stop { Reason::Stop } else { Reason::Length },
                    Stats {
                        rounds: (i + 1) as u64,
                        min_rows: 1,
                        prefill_seconds: Some(prefill_ns as f64 / 1e9),
                        ..Stats::default()
                    },
                    "",
                );
                return Ok(());
            }
            self.driver.lock().unwrap().advance(token)?;
        }
        Self::finish(
            job,
            Reason::Length,
            Stats {
                prefill_seconds: Some(prefill_ns as f64 / 1e9),
                ..Stats::default()
            },
            "",
        );
        Ok(())
    }

    /// The store lookup and restore at request opening (upstream
    /// `core/lane_stream.zig:105 kept` + `core/lane_cache_queue.zig:57
    /// lookup`, and the backend restore `qwen27_slots.zig:29 opening`): the
    /// store's `beginUser` restores the family's snapshot through
    /// `Snapshots::restore` and returns the marks/from; a refused restore
    /// falls back to a fresh pass inside the store. Requests the cache does
    /// not key (untaught, prompt-only, prompt logprobs, scoped, or with
    /// images/audio) keep the plain from-0 plan.
    fn open_plan(&self, job: &Job, spans: &[[u32; 2]]) -> Plan {
        let Some(store) = &self.cache else {
            return Plan::default();
        };
        let r = &job.request;
        if r.untaught
            || r.prompt_only()
            || r.prompt_logprobs.is_some()
            || r.scope != 0
            || !r.images.is_empty()
            || !r.audios.is_empty()
        {
            return Plan::default();
        }
        let mut store = store.lock().unwrap();
        let previous_salt = store.salt;
        store.salt = r.cache_salt();
        let previous_messages =
            std::mem::replace(&mut store.message_starts, r.message_starts.to_vec());
        let prefixes = self.queued_prefixes();
        let previous_guard = store.reservation_guard.take();
        if let Some(guard) = Self::queue_guard(&store, &prefixes) {
            store.reservation_guard = Some(guard);
        }
        let plan = store.begin_user(
            r.cache_key(),
            r.born_len(),
            r.rewind_len,
            r.user_end,
            r.shared_prefixes,
            r.chunks,
            std::ptr::null_mut(),
            spans,
        );
        store.reservation_guard = previous_guard;
        store.salt = previous_salt;
        store.message_starts = previous_messages;
        plan
    }

    fn drafts_enabled(&self, job: &Job) -> bool {
        // upstream serial_host.zig:80-84 routes by the null check alone
        // (the port's has_drafts flag — a probe call here would make the
        // driver produce a phantom batch before the walk ever runs)
        job.request.drafts
            && job.request.sampling.is_none()
            && job.request.stop.is_none()
            && self.driver.lock().unwrap().has_drafts()
    }

    /// The unplanned checkpoint row for a pass opening at `at`
    /// (`qwen27_slots.zig:63`, `qwen27_resume.zig:188 cachePoint`).
    fn checkpoint_candidate(
        &self,
        job: &Job,
        decode_spans: &[[u32; 2]],
        marks: &[u32],
        at: usize,
        chunk: usize,
    ) -> u32 {
        let (Some(store), Some(hooks)) = (&self.cache, &self.hooks) else {
            return 0;
        };
        let store = store.lock().unwrap();
        let generation = store.request_gen();
        let view = CacheView {
            prompt: job.request.prompt,
            context: job.request.prompt,
            chunks: job.request.chunks,
            decode_spans,
            key: if job.request.cache_key.is_empty() {
                &[]
            } else {
                job.request.cache_key
            },
            history_len: job.request.history_len,
            max_new: job.request.max_tokens,
            marks,
            finished: false,
            failed: false,
            reason: StreamReason::None,
            salted: job.request.salted,
            generation,
        };
        hooks
            .lock()
            .unwrap()
            .checkpoint_point(&store, &view, at, chunk)
    }

    /// The slot release hook for a request that did not finish cleanly
    /// (`qwen27_slots.zig:443`): the hooks' guard decides whether anything
    /// is kept.
    fn release_request(
        &self,
        job: &Job,
        reply: &[u32],
        failed: bool,
        finished: bool,
        reason: StreamReason,
    ) {
        let (Some(store), Some(hooks)) = (&self.cache, &self.hooks) else {
            return;
        };
        let mut store = store.lock().unwrap();
        let stands = self.driver.lock().unwrap().fed().unwrap_or(0) as u32;
        let generation = store.request_gen();
        let mut context = job.request.prompt.to_vec();
        context.extend_from_slice(reply);
        let decode_spans: Vec<[u32; 2]> = job
            .request
            .decode_spans
            .iter()
            .map(|s| [s.start, s.end])
            .collect();
        let view = CacheView {
            prompt: job.request.prompt,
            context: &context,
            chunks: job.request.chunks,
            decode_spans: &decode_spans,
            key: if job.request.cache_key.is_empty() {
                &[]
            } else {
                job.request.cache_key
            },
            history_len: job.request.history_len,
            max_new: job.request.max_tokens,
            marks: &[],
            finished,
            failed,
            reason,
            salted: job.request.salted,
            generation,
        };
        let _ = hooks.lock().unwrap().release(&mut store, &view, stands);
    }

    /// A finished reply's state stands where a prompt pass of prompt and
    /// reply would: keep it for the next turn (upstream serial_host.zig:246
    /// keepReply). A wired family hook (`qwen27_served.zig:109 keepReply`)
    /// handles the keep first; otherwise the host's plain keep runs.
    fn finish_reply(self: &Arc<Self>, job: &Job, reply: &[u32], reason: StreamReason) {
        let prompt_len = job.request.prompt.len();
        if reply.is_empty() {
            return;
        }
        let Some(store) = &self.cache else { return };
        let mut store = store.lock().unwrap();
        let Some(fed) = self.driver.lock().unwrap().fed() else {
            return;
        };
        let stands = fed;
        let mut tokens = job.request.prompt.to_vec();
        tokens.extend_from_slice(reply);
        let decode_spans: Vec<[u32; 2]> = job
            .request
            .decode_spans
            .iter()
            .map(|s| [s.start, s.end])
            .collect();
        if let Some(hooks) = &self.hooks {
            let generation = store.request_gen();
            let view = CacheView {
                prompt: job.request.prompt,
                context: &tokens,
                chunks: job.request.chunks,
                decode_spans: &decode_spans,
                key: if job.request.cache_key.is_empty() {
                    &[]
                } else {
                    job.request.cache_key
                },
                history_len: job.request.history_len,
                max_new: job.request.max_tokens,
                marks: &[],
                finished: true,
                failed: false,
                reason,
                salted: job.request.salted,
                generation,
            };
            if hooks
                .lock()
                .unwrap()
                .keep_reply(&mut store, &view, stands as u32)
            {
                return;
            }
        }
        if stands + 1 < (prompt_len + reply.len()) as u64
            || stands > (prompt_len + reply.len()) as u64
        {
            eprintln!(
                "reply state not kept: the engine stands at {stands} tokens, the reply ends at {}",
                prompt_len + reply.len()
            );
            return;
        }
        let spans = cache_modes::reply(&decode_spans, prompt_len as u32, stands as u32);
        self.keep_guarded(
            &mut store,
            &tokens,
            stands as u32,
            job.request.chunks,
            &spans,
        );
    }

    /// A drafted request's rounds (upstream serial_host.zig:265
    /// serveDrafted).
    fn serve_drafted(self: &Arc<Self>, job: &mut Job, prefill_ns: u64) -> Result<(), String> {
        {
            let mut driver = self.driver.lock().unwrap();
            driver.draft_begin(job.request.prompt, job.request.max_tokens, job.request.eos)?;
        }
        let mut stats = Stats {
            prefill_seconds: Some(prefill_ns as f64 / 1e9),
            ..Stats::default()
        };
        let start = Instant::now();
        let mut emitted: u32 = 0;
        let mut reply: Vec<u32> = Vec::new();
        while emitted < job.request.max_tokens {
            {
                let queue = self.queue.lock().unwrap();
                if Self::stop_requested(&queue, &self.closing) {
                    drop(queue);
                    self.release_request(job, &reply, false, false, StreamReason::Cancelled);
                    Self::finish(job, Reason::Cancelled, stats, "");
                    return Ok(());
                }
            }
            let remaining = job.request.max_tokens - emitted;
            let eos: Vec<u32> = job.request.eos.to_vec();
            let batch = self
                .driver
                .lock()
                .unwrap()
                .draft_batch(remaining, &eos)?
                .ok_or("BadDriver")?;
            if batch.tokens.is_empty() || batch.tokens.len() > MAX_ROUND.min(remaining as usize) {
                return Err("BadDraftBatch".into());
            }
            for (index, &token) in batch.tokens.iter().enumerate() {
                if job.request.eos.contains(&token) && index + 1 != batch.tokens.len() {
                    return Err("BadDraftBatch".into());
                }
            }
            stats.rounds += batch.stats.rounds;
            stats.drafted += batch.stats.drafted;
            stats.accepted += batch.stats.accepted;
            if batch.stats.min_rows > 0 {
                stats.min_rows = if stats.min_rows == 0 {
                    batch.stats.min_rows
                } else {
                    stats.min_rows.min(batch.stats.min_rows)
                };
            }
            if !batch.stats.telemetry_json.is_empty() {
                stats.telemetry_json = batch.stats.telemetry_json.clone();
            }
            {
                let queue = self.queue.lock().unwrap();
                if Self::stop_requested(&queue, &self.closing) {
                    drop(queue);
                    self.release_request(job, &reply, false, false, StreamReason::Cancelled);
                    Self::finish(job, Reason::Cancelled, stats, "");
                    return Ok(());
                }
            }
            Self::emit(job, Event::Tokens(&batch.tokens));
            emitted += batch.tokens.len() as u32;
            reply.extend_from_slice(&batch.tokens);
            {
                let mut queue = self.queue.lock().unwrap();
                queue.generated_count = emitted;
            }
            let stop = job
                .request
                .eos
                .contains(batch.tokens.last().expect("a nonempty batch"));
            if stop || emitted == job.request.max_tokens {
                let ns = start.elapsed().as_nanos() as u64;
                {
                    let mut queue = self.queue.lock().unwrap();
                    queue.decode_rate = emitted as f64 * 1e9 / ns.max(1) as f64;
                }
                let stream_reason = if stop {
                    StreamReason::Stop
                } else {
                    StreamReason::Length
                };
                self.finish_reply(job, &reply, stream_reason);
                Self::finish(
                    job,
                    if stop { Reason::Stop } else { Reason::Length },
                    stats,
                    "",
                );
                return Ok(());
            }
        }
        Self::finish(job, Reason::Length, stats, "");
        Ok(())
    }

    fn foreground_queued(&self) -> bool {
        let queue = self.queue.lock().unwrap();
        !queue.queued.is_empty() && !queue.queued[0].request.background
    }
}

// the api types the port's serial host reads (upstream engine_api.zig's
// shapes; the engine crate owns them)
pub use tensorfold_engine::engine::SubmitError;

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::engine::Info;
    use tensorfold_engine::event::Finished;

    /// A driver that counts the walks and feeds fixed tokens.
    struct TestDriver {
        tokens: Vec<u32>,
        at: usize,
        info: Info,
    }

    impl TestDriver {
        fn new(tokens: Vec<u32>) -> TestDriver {
            TestDriver {
                tokens,
                at: 0,
                info: Info {
                    name: "test".into(),
                    lanes: 1,
                    context_window: 1024,
                    prefill_step: 8,
                    ..Info::default()
                },
            }
        }
    }

    impl Driver for TestDriver {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }

        fn info(&self) -> Info {
            self.info.clone()
        }
        fn has_drafts(&self) -> bool {
            false
        }
        fn reset(&mut self) -> Result<(), String> {
            self.at = 0;
            Ok(())
        }
        fn prompt_chunk(&mut self, _ids: &[u32], _last: bool) -> Result<(), String> {
            Ok(())
        }
        fn draw(
            &mut self,
            _sampling: Option<tensorfold_engine::sampling::Sampling>,
        ) -> Result<u32, String> {
            let t = self.tokens[self.at % self.tokens.len()];
            self.at += 1;
            Ok(t)
        }
        fn advance(&mut self, _token: u32) -> Result<(), String> {
            Ok(())
        }
    }

    /// A plain reply over a fixed driver: the prompt's chunks, the draws and
    /// the finish's stats (upstream serial_host.zig's own shape, live).
    #[test]
    fn a_plain_reply_walks_the_host() {
        let driver = Box::new(TestDriver::new(vec![7, 8, 9]));
        let host = Host::<NoSnap>::init(driver, None).unwrap();
        // the sink's events ride a shared vec the test reads at the end
        let sink_ptr = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        // the sink's events ride a shared vec the test reads at the end
        struct SharedSink(Arc<std::sync::Mutex<Vec<String>>>);
        impl tensorfold_engine::engine::EventSink for SharedSink {
            fn event(&mut self, _id: Id, event: Event<'_>) {
                let text = match event {
                    Event::Finished(Finished { reason, stats, .. }) => {
                        format!("finished {reason:?} rounds {}", stats.rounds)
                    }
                    Event::Tokens(t) => format!("tokens {}", t.len()),
                    Event::Prefilled(n) => format!("prefilled {n}"),
                    _ => "other".into(),
                };
                self.0.lock().unwrap().push(text);
            }
        }
        let request = Request {
            prompt: &[1, 2, 3, 4, 5],
            max_tokens: 4,
            eos: &[9],
            ..Request::default()
        };
        let sink = Box::new(SharedSink(Arc::clone(&sink_ptr)));
        host.submit(
            1,
            Request::<'static> {
                prompt: request.prompt.to_vec().leak(),
                eos: request.eos.to_vec().leak(),
                max_tokens: 4,
                ..Request::default()
            },
            sink,
        )
        .unwrap();
        // wait for the finish
        for _ in 0..200 {
            if sink_ptr
                .lock()
                .unwrap()
                .iter()
                .any(|e| e.starts_with("finished"))
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let events = sink_ptr.lock().unwrap();
        assert!(
            events.iter().any(|e| e.starts_with("prefilled")),
            "the prefilled event lands"
        );
        let tokens_events = events.iter().filter(|e| e.starts_with("tokens")).count();
        assert!(
            (1..=3).contains(&tokens_events),
            "eos 9 ends the reply by the third draw (got {tokens_events}; events: {:?})",
            *events
        );
        assert!(
            events.iter().any(|e| e.contains("Stop")),
            "the finish is a stop"
        );
    }

    /// The port's no-cache arm (the family without a prompt cache).
    pub struct NoSnap;

    impl crate::prompt_cache::Snapshots for NoSnap {
        fn bytes(&self, _at: u32) -> u64 {
            0
        }
        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _at: u32,
        ) -> Result<crate::prompt_cache::Saved, crate::prompt_cache::StoreError> {
            Err(crate::prompt_cache::StoreError::NotAtMark)
        }
        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &crate::prompt_cache::Saved,
        ) -> Result<(), crate::prompt_cache::StoreError> {
            Err(crate::prompt_cache::StoreError::NotAtMark)
        }
        fn drop_saved(&mut self, _saved: crate::prompt_cache::Saved) {}
        fn saved_ptr(_saved: &crate::prompt_cache::Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }
    }

    /// The blocked-prompt target (upstream serial_host_test.zig:22's
    /// Target): the prefill chunk blocks until the test releases, and the
    /// draws return the position (the counts the walks assert).
    #[derive(Clone)]
    struct Target {
        inner: std::sync::Arc<std::sync::Mutex<TargetInner>>,
    }

    #[derive(Default)]
    struct TargetInner {
        position: u32,
        chunk_count: u32,
        resets: u32,
        blocked: bool,
        release: bool,
    }

    impl Target {
        fn new(release: bool) -> Target {
            Target {
                inner: std::sync::Arc::new(std::sync::Mutex::new(TargetInner {
                    release,
                    ..TargetInner::default()
                })),
            }
        }

        fn wait_blocked(&self) {
            for _ in 0..2000 {
                let g = self.inner.lock().unwrap();
                if g.blocked {
                    return;
                }
                drop(g);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            panic!("the target never blocked");
        }

        fn unblock(&self) {
            self.inner.lock().unwrap().release = true;
        }
    }

    impl Driver for Target {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
        fn info(&self) -> Info {
            Info {
                name: "fixture".into(),
                context_window: 128,
                prefill_step: 2,
                ..Info::default()
            }
        }
        fn has_drafts(&self) -> bool {
            false
        }
        fn reset(&mut self) -> Result<(), String> {
            let mut g = self.inner.lock().unwrap();
            g.position = 0;
            g.chunk_count = 0;
            g.resets += 1;
            Ok(())
        }
        fn prompt_chunk(&mut self, ids: &[u32], _last: bool) -> Result<(), String> {
            let mut g = self.inner.lock().unwrap();
            g.position += ids.len() as u32;
            g.chunk_count += 1;
            for _ in 0..2000 {
                g.blocked = !g.release;
                let ready = g.release;
                drop(g);
                if ready {
                    return Ok(());
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
                g = self.inner.lock().unwrap();
            }
            Err("TargetBlocked".into())
        }
        fn draw(
            &mut self,
            _sampling: Option<tensorfold_engine::sampling::Sampling>,
        ) -> Result<u32, String> {
            Ok(self.inner.lock().unwrap().position)
        }
        fn advance(&mut self, _token: u32) -> Result<(), String> {
            self.inner.lock().unwrap().position += 1;
            Ok(())
        }
    }

    /// The reply's sink, shared (upstream's Box with its mutex).
    #[derive(Clone)]
    struct ReplySink {
        inner: std::sync::Arc<std::sync::Mutex<ReplyInner>>,
    }

    #[derive(Default)]
    struct ReplyInner {
        tokens: Vec<u32>,
        done: Option<Reason>,
        prefilled: bool,
        prefilled_from: Option<u32>,
    }

    impl tensorfold_engine::engine::EventSink for ReplySink {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            let mut g = self.inner.lock().unwrap();
            match e {
                Event::Tokens(t) => g.tokens.extend_from_slice(t),
                Event::Prefilled(n) => {
                    g.prefilled = true;
                    g.prefilled_from = Some(n);
                }
                Event::Finished(f) => g.done = Some(f.reason),
                _ => {}
            }
        }
    }

    impl ReplySink {
        fn new() -> ReplySink {
            ReplySink {
                inner: std::sync::Arc::new(std::sync::Mutex::new(ReplyInner::default())),
            }
        }
        fn wait(&self) -> Reason {
            for _ in 0..2000 {
                let g = self.inner.lock().unwrap();
                if let Some(r) = g.done {
                    return r;
                }
                drop(g);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            panic!("NoCompletion");
        }
    }

    #[test]
    fn serial_host_uses_prompt_cuts_and_resets_independent_queued_requests() {
        // upstream serial_host_test.zig:88's test
        let target = Target::new(true);
        let b1 = ReplySink::new();
        let b2 = ReplySink::new();
        let host = Host::<NoSnap>::init(Box::new(target.clone()), None).unwrap();
        assert!(host.info().plain_only);
        let r1 = Request {
            prompt: Box::leak(vec![1u32, 2, 3].into_boxed_slice()),
            max_tokens: 3,
            chunks: Box::leak(vec![1u32].into_boxed_slice()),
            ..Request::default()
        };
        let r2 = Request {
            prompt: Box::leak(vec![4u32].into_boxed_slice()),
            max_tokens: 2,
            ..Request::default()
        };
        host.submit(1, r1, Box::new(b1.clone())).unwrap();
        host.submit(2, r2, Box::new(b2.clone())).unwrap();
        assert_eq!(b1.wait(), Reason::Length);
        assert_eq!(b2.wait(), Reason::Length);
        {
            let g1 = b1.inner.lock().unwrap();
            assert_eq!(g1.tokens, [3u32, 4, 5]);
            assert!(g1.prefilled);
        }
        {
            let g2 = b2.inner.lock().unwrap();
            assert_eq!(g2.tokens, [1u32, 2]);
            assert!(g2.prefilled);
        }
        assert_eq!(target.inner.lock().unwrap().resets, 2);
        let mut stream_tokens: Vec<u32> = Vec::new();
        let status = host.status(&mut stream_tokens);
        assert_eq!(status.generation_tokens, 0);
        host.stop();
    }

    #[test]
    fn canceling_queued_work_leaves_the_running_driver_and_request_lifetime_intact() {
        // upstream serial_host_test.zig:116's test
        let target = Target::new(false); // the prompt chunk blocks
        let b1 = ReplySink::new();
        let b2 = ReplySink::new();
        let host = Host::<NoSnap>::init(Box::new(target.clone()), None).unwrap();
        let r1 = Request {
            prompt: Box::leak(vec![1u32].into_boxed_slice()),
            max_tokens: 2,
            ..Request::default()
        };
        let r2 = Request {
            prompt: Box::leak(vec![2u32].into_boxed_slice()),
            max_tokens: 2,
            ..Request::default()
        };
        host.submit(1, r1, Box::new(b1.clone())).unwrap();
        target.wait_blocked();
        host.submit(2, r2, Box::new(b2.clone())).unwrap();
        host.cancel(2);
        assert_eq!(b2.wait(), Reason::Cancelled);
        target.unblock();
        assert_eq!(b1.wait(), Reason::Length);
        assert_eq!(b1.inner.lock().unwrap().tokens, [1u32, 2]);
        assert_eq!(b2.inner.lock().unwrap().tokens.len(), 0);
        assert_eq!(target.inner.lock().unwrap().resets, 1);
        host.stop();
    }

    /// The decode-span recorder (upstream serial_host_test.zig:137's
    /// Spans): every prompt/decode chunk lands as (decoded, position, rows).
    #[derive(Clone)]
    struct Spans {
        inner: std::sync::Arc<std::sync::Mutex<SpansInner>>,
    }

    #[derive(Default)]
    struct SpansInner {
        calls: Vec<[u32; 3]>,
        position: u32,
    }

    impl Spans {
        fn new() -> Spans {
            Spans {
                inner: std::sync::Arc::new(std::sync::Mutex::new(SpansInner::default())),
            }
        }
        fn record(&self, decoded: u32, ids: usize) {
            let mut g = self.inner.lock().unwrap();
            let at = g.position;
            g.calls.push([decoded, at, ids as u32]);
            g.position += ids as u32;
        }
    }

    impl Driver for Spans {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
        fn info(&self) -> Info {
            Info {
                name: "spans".into(),
                context_window: 128,
                prefill_step: 4,
                ..Info::default()
            }
        }
        fn reset(&mut self) -> Result<(), String> {
            self.inner.lock().unwrap().position = 0;
            Ok(())
        }
        fn prompt_chunk(&mut self, ids: &[u32], _last: bool) -> Result<(), String> {
            self.record(0, ids.len());
            Ok(())
        }
        fn decode_chunk(&mut self, ids: &[u32], _last: bool) -> Result<(), String> {
            self.record(1, ids.len());
            Ok(())
        }
        fn draw(
            &mut self,
            _sampling: Option<tensorfold_engine::sampling::Sampling>,
        ) -> Result<u32, String> {
            Ok(0)
        }
        fn advance(&mut self, _token: u32) -> Result<(), String> {
            self.inner.lock().unwrap().position += 1;
            Ok(())
        }
    }

    #[test]
    fn reply_spans_prefill_as_decoded_rows_cutting_the_prompts_chunks_at_their_edges() {
        // upstream serial_host_test.zig:173's test
        let s = Spans::new();
        let b = ReplySink::new();
        let host = Host::<NoSnap>::init(Box::new(s.clone()), None).unwrap();
        let ids: Vec<u32> = (0..20u32).collect();
        let request = Request {
            prompt: Box::leak(ids.into_boxed_slice()),
            max_tokens: 1,
            decode_spans: Box::leak(
                vec![
                    tensorfold_engine::request::Span { start: 5, end: 9 },
                    tensorfold_engine::request::Span { start: 14, end: 16 },
                ]
                .into_boxed_slice(),
            ),
            ..Request::default()
        };
        host.submit(1, request, Box::new(b.clone())).unwrap();
        b.wait();
        let want: Vec<[u32; 3]> = vec![
            [0, 0, 4],
            [0, 4, 1],
            [1, 5, 4],
            [0, 9, 4],
            [0, 13, 1],
            [1, 14, 2],
            [0, 16, 4],
        ];
        assert_eq!(s.inner.lock().unwrap().calls, want);
        host.stop();
    }

    /// The draft-batch fixture (upstream serial_batch_test.zig:6's
    /// Fixture): the draws count and advance, the batches count and
    /// record the budget, the bad modes return the malformed batches.
    #[derive(Clone)]
    struct Fixture {
        inner: std::sync::Arc<std::sync::Mutex<FixtureInner>>,
        started: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    struct FixtureInner {
        next: u32,
        draws: usize,
        batches: usize,
        budget: u32,
        bad: u8,
        slow: bool,
        words: Vec<u32>,
    }

    impl Fixture {
        fn new() -> Fixture {
            Fixture {
                inner: std::sync::Arc::new(std::sync::Mutex::new(FixtureInner {
                    next: 100,
                    draws: 0,
                    batches: 0,
                    budget: 0,
                    bad: 0,
                    slow: false,
                    words: vec![0; crate::serial_host::MAX_ROUND + 1],
                })),
                started: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            }
        }
    }

    impl Driver for Fixture {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
        fn info(&self) -> Info {
            Info {
                name: "fixture".into(),
                context_window: 128,
                prefill_step: 16,
                ..Info::default()
            }
        }
        fn has_drafts(&self) -> bool {
            true
        }
        fn reset(&mut self) -> Result<(), String> {
            self.inner.lock().unwrap().next = 100;
            Ok(())
        }
        fn prompt_chunk(&mut self, _ids: &[u32], _last: bool) -> Result<(), String> {
            Ok(())
        }
        fn draw(
            &mut self,
            _sampling: Option<tensorfold_engine::sampling::Sampling>,
        ) -> Result<u32, String> {
            let mut g = self.inner.lock().unwrap();
            g.draws += 1;
            Ok(g.next)
        }
        fn advance(&mut self, token: u32) -> Result<(), String> {
            let mut g = self.inner.lock().unwrap();
            if g.next != token {
                return Err("BadAdvance".into());
            }
            g.next += 1;
            Ok(())
        }
        fn draft_batch(&mut self, remaining: u32, eos: &[u32]) -> Result<Option<Batch>, String> {
            use std::sync::atomic::Ordering;
            let mut g = self.inner.lock().unwrap();
            g.batches += 1;
            g.budget = g.budget.max(remaining);
            self.started.store(true, Ordering::Release);
            if g.slow {
                drop(g);
                std::thread::sleep(std::time::Duration::from_millis(30));
                g = self.inner.lock().unwrap();
            }
            match g.bad {
                1 => Ok(Some(Batch {
                    tokens: Vec::new(),
                    stats: Stats::default(),
                })),
                2 => Ok(Some(Batch {
                    tokens: g.words.clone(),
                    stats: Stats::default(),
                })),
                3 => {
                    g.words[0] = eos[0];
                    g.words[1] = 104;
                    Ok(Some(Batch {
                        tokens: g.words[..2].to_vec(),
                        stats: Stats::default(),
                    }))
                }
                _ => {
                    let mut count = 0usize;
                    while count < (remaining as usize).min(16) {
                        let token = g.next;
                        g.words[count] = token;
                        g.next += 1;
                        count += 1;
                        if eos.contains(&token) {
                            break;
                        }
                    }
                    Ok(Some(Batch {
                        tokens: g.words[..count].to_vec(),
                        stats: Stats {
                            rounds: 1,
                            drafted: count as u64 - 1,
                            accepted: count as u64 - 1,
                            min_rows: 2,
                            ..Stats::default()
                        },
                    }))
                }
            }
        }
    }

    /// The reply box with the token-event cancel hook (upstream's Box —
    /// the sink cancels its own request from its tokens event, the port's
    /// handle riding the closure's Arc).
    #[derive(Clone)]
    struct BatchBox {
        inner: std::sync::Arc<std::sync::Mutex<BatchInner>>,
    }

    #[derive(Default)]
    struct BatchInner {
        tokens: Vec<u32>,
        reason: Option<Reason>,
        stats: Stats,
        message: String,
        token_events: usize,
    }

    impl tensorfold_engine::engine::EventSink for BatchBox {
        fn event(&mut self, id: Id, e: Event<'_>) {
            let mut g = self.inner.lock().unwrap();
            match e {
                Event::Tokens(t) => {
                    g.tokens.extend_from_slice(t);
                    g.token_events += 1;
                }
                Event::Finished(f) => {
                    g.reason = Some(f.reason);
                    g.stats = f.stats;
                    g.message = f.message;
                }
                _ => {}
            }
            let _ = id;
        }
    }

    impl BatchBox {
        fn new() -> BatchBox {
            BatchBox {
                inner: std::sync::Arc::new(std::sync::Mutex::new(BatchInner::default())),
            }
        }
        fn wait(&self) {
            for _ in 0..2000 {
                let g = self.inner.lock().unwrap();
                if g.reason.is_some() {
                    return;
                }
                drop(g);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            panic!("HostTimeout");
        }
    }

    fn stop_check() -> Box<dyn tensorfold_engine::request::StopCheck> {
        struct Stop;
        impl tensorfold_engine::request::StopCheck for Stop {
            fn should_stop(&mut self, tokens: &[u32]) -> bool {
                tokens.len() == 4
            }
        }
        Box::new(Stop)
    }

    #[test]
    fn draft_batch_routing_bounded_delivery_and_eos_preserve_shared_host_events() {
        // upstream serial_batch_test.zig:101's test — the six modes
        for mode in 0..6usize {
            let f = Fixture::new();
            let b = BatchBox::new();
            let host = Host::<NoSnap>::init(Box::new(f.clone()), None).unwrap();
            assert!(!host.info().plain_only);
            let request = Request {
                prompt: Box::leak(vec![1u32].into_boxed_slice()),
                max_tokens: 20,
                drafts: mode != 1,
                sampling: if mode == 2 {
                    Some(tensorfold_engine::sampling::Sampling {
                        seed: 7,
                        ..tensorfold_engine::sampling::Sampling::default()
                    })
                } else {
                    None
                },
                stop: if mode == 3 { Some(stop_check()) } else { None },
                eos: if mode == 4 {
                    Box::leak(vec![103u32].into_boxed_slice())
                } else {
                    &[]
                },
                ..Request::default()
            };
            if mode == 5 {
                f.inner.lock().unwrap().bad = 1;
            }
            host.submit(1, request, Box::new(b.clone())).unwrap();
            b.wait();
            if mode == 5 {
                let g = b.inner.lock().unwrap();
                assert_eq!(g.reason, Some(Reason::Failed));
                assert_eq!(g.message, "BadDraftBatch");
                continue;
            }
            let count: usize = if mode == 3 || mode == 4 { 4 } else { 20 };
            {
                let g = b.inner.lock().unwrap();
                assert_eq!(g.tokens.len(), count);
                for (i, token) in g.tokens[..count].iter().enumerate() {
                    assert_eq!(*token, 100 + i as u32);
                }
            }
            let fg = f.inner.lock().unwrap();
            if mode == 1 || mode == 2 || mode == 3 {
                assert_eq!(fg.batches, 0);
                assert_eq!(fg.draws, count);
            } else {
                assert_eq!(fg.draws, 0);
                assert_eq!(fg.budget, 20);
                assert_eq!(b.inner.lock().unwrap().stats.min_rows, 2);
            }
            drop(fg);
            let want = if count == 4 {
                Reason::Stop
            } else {
                Reason::Length
            };
            assert_eq!(b.inner.lock().unwrap().reason, Some(want));
            host.stop();
        }
    }

    #[test]
    fn draft_cancellation_publishes_a_complete_returned_round_and_resets_the_next_request() {
        // upstream serial_batch_test.zig:133's test
        let f = Fixture::new();
        let host = Host::<NoSnap>::init(Box::new(f.clone()), None).unwrap();
        // the sink cancels its own request from its first tokens event
        let canceled = BatchBox::new();
        struct CancelSink {
            inner: std::sync::Arc<std::sync::Mutex<BatchInner>>,
            host: std::sync::Arc<Host<NoSnap>>,
        }
        impl tensorfold_engine::engine::EventSink for CancelSink {
            fn event(&mut self, id: Id, e: Event<'_>) {
                match e {
                    Event::Tokens(t) => {
                        let mut g = self.inner.lock().unwrap();
                        g.tokens.extend_from_slice(t);
                        g.token_events += 1;
                        drop(g);
                        self.host.cancel(id);
                    }
                    Event::Finished(f) => {
                        let mut g = self.inner.lock().unwrap();
                        g.reason = Some(f.reason);
                        g.stats = f.stats;
                        g.message = f.message;
                    }
                    _ => {}
                }
            }
        }
        let request = Request {
            prompt: Box::leak(vec![1u32].into_boxed_slice()),
            max_tokens: 20,
            ..Request::default()
        };
        host.submit(
            3,
            request,
            Box::new(CancelSink {
                inner: std::sync::Arc::clone(&canceled.inner),
                host: std::sync::Arc::clone(&host),
            }),
        )
        .unwrap();
        canceled.wait();
        {
            let g = canceled.inner.lock().unwrap();
            assert_eq!(g.reason, Some(Reason::Cancelled));
            assert_eq!(g.tokens.len(), 16);
            assert_eq!(g.token_events, 1);
        }
        assert_eq!(f.inner.lock().unwrap().batches, 1);
        let next = BatchBox::new();
        let short = Request {
            prompt: Box::leak(vec![1u32].into_boxed_slice()),
            max_tokens: 3,
            ..Request::default()
        };
        host.submit(4, short, Box::new(next.clone())).unwrap();
        next.wait();
        {
            let g = next.inner.lock().unwrap();
            assert_eq!(g.reason, Some(Reason::Length));
            assert_eq!(&g.tokens[..3], &[100u32, 101, 102]);
        }
        host.stop();
    }

    #[test]
    fn a_returned_draft_round_cannot_include_tokens_after_eos() {
        // upstream serial_batch_test.zig:153's test
        let f = Fixture::new();
        f.inner.lock().unwrap().bad = 3;
        let b = BatchBox::new();
        let host = Host::<NoSnap>::init(Box::new(f), None).unwrap();
        let request = Request {
            prompt: Box::leak(vec![1u32].into_boxed_slice()),
            max_tokens: 20,
            eos: Box::leak(vec![103u32].into_boxed_slice()),
            ..Request::default()
        };
        host.submit(5, request, Box::new(b.clone())).unwrap();
        b.wait();
        let g = b.inner.lock().unwrap();
        assert_eq!(g.reason, Some(Reason::Failed));
        assert_eq!(g.message, "BadDraftBatch");
        assert_eq!(g.tokens.len(), 0);
        host.stop();
    }

    #[test]
    fn invalid_oversized_batches_and_canceled_active_callbacks_emit_no_stale_tokens() {
        // upstream serial_batch_test.zig:165's test — both arms
        for cancel in [false, true] {
            let f = Fixture::new();
            {
                let mut g = f.inner.lock().unwrap();
                g.bad = if cancel { 0 } else { 2 };
                g.slow = cancel;
            }
            let b = BatchBox::new();
            let host = Host::<NoSnap>::init(Box::new(f.clone()), None).unwrap();
            let request = Request {
                prompt: Box::leak(vec![1u32].into_boxed_slice()),
                max_tokens: 20,
                ..Request::default()
            };
            host.submit(2, request, Box::new(b.clone())).unwrap();
            if cancel {
                use std::sync::atomic::Ordering;
                while !f.started.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                host.cancel(2);
            }
            b.wait();
            let g = b.inner.lock().unwrap();
            assert_eq!(g.tokens.len(), 0);
            assert_eq!(
                g.reason,
                Some(if cancel {
                    Reason::Cancelled
                } else {
                    Reason::Failed
                })
            );
            host.stop();
        }
    }

    /// A driver with a fed position for the cache-hook wiring walk.
    struct HookedDriver {
        position: u64,
        fail_prompt: bool,
    }

    impl Driver for HookedDriver {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
        fn info(&self) -> Info {
            Info {
                name: "hooked".into(),
                context_window: 64,
                prefill_step: 8,
                ..Info::default()
            }
        }
        fn reset(&mut self) -> Result<(), String> {
            self.position = 0;
            Ok(())
        }
        fn prompt_chunk(&mut self, ids: &[u32], _last: bool) -> Result<(), String> {
            if self.fail_prompt {
                return Err("FakeFailure".into());
            }
            self.position += ids.len() as u64;
            Ok(())
        }
        fn draw(
            &mut self,
            _sampling: Option<tensorfold_engine::sampling::Sampling>,
        ) -> Result<u32, String> {
            Ok(self.position as u32)
        }
        fn advance(&mut self, _token: u32) -> Result<(), String> {
            self.position += 1;
            Ok(())
        }
        fn fed(&mut self) -> Option<u64> {
            Some(self.position)
        }
    }

    /// Records the host's hook calls through the worker thread.
    struct RecordingHooks {
        calls: Arc<std::sync::Mutex<Vec<(String, u32)>>>,
    }

    impl CacheHooks<NoSnap> for RecordingHooks {
        fn checkpoint_point(
            &mut self,
            _store: &Store<NoSnap>,
            _view: &CacheView<'_>,
            _at: usize,
            _chunk: usize,
        ) -> u32 {
            self.calls.lock().unwrap().push(("point".into(), 4));
            4
        }

        fn checkpoint(
            &mut self,
            _store: &mut Store<NoSnap>,
            _view: &CacheView<'_>,
            at: u32,
        ) -> bool {
            self.calls.lock().unwrap().push(("checkpoint".into(), at));
            true
        }

        fn keep_reply(
            &mut self,
            _store: &mut Store<NoSnap>,
            _view: &CacheView<'_>,
            stands: u32,
        ) -> bool {
            self.calls.lock().unwrap().push(("keep".into(), stands));
            true
        }

        fn release(
            &mut self,
            _store: &mut Store<NoSnap>,
            _view: &CacheView<'_>,
            stands: u32,
        ) -> bool {
            self.calls.lock().unwrap().push(("release".into(), stands));
            true
        }
    }

    struct LookupSnapshot {
        at: u32,
    }

    #[derive(Default)]
    struct LookupFamilyState {
        restored: Vec<u32>,
        saved: Vec<u32>,
    }

    #[derive(Clone)]
    struct LookupFamily {
        inner: Arc<std::sync::Mutex<LookupFamilyState>>,
    }

    impl crate::prompt_cache::Snapshots for LookupFamily {
        fn bytes(&self, _at: u32) -> u64 {
            1024
        }

        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            at: u32,
        ) -> Result<crate::prompt_cache::Saved, crate::prompt_cache::StoreError> {
            self.inner.lock().unwrap().saved.push(at);
            Ok(Box::new(LookupSnapshot { at }))
        }

        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            saved: &crate::prompt_cache::Saved,
        ) -> Result<(), crate::prompt_cache::StoreError> {
            let st = saved
                .downcast_ref::<LookupSnapshot>()
                .ok_or(crate::prompt_cache::StoreError::RestoreRejected)?;
            self.inner.lock().unwrap().restored.push(st.at);
            Ok(())
        }

        fn drop_saved(&mut self, _saved: crate::prompt_cache::Saved) {}

        fn saved_ptr(saved: &crate::prompt_cache::Saved) -> *mut core::ffi::c_void {
            saved
                .downcast_ref::<LookupSnapshot>()
                .map_or(std::ptr::null_mut(), |s| {
                    s as *const LookupSnapshot as *mut _
                })
        }
    }

    #[derive(Default)]
    struct LookupDriverLog {
        resets: u32,
        chunks: Vec<Vec<u32>>,
    }

    #[derive(Clone)]
    struct LookupDriver {
        log: Arc<std::sync::Mutex<LookupDriverLog>>,
    }

    impl Driver for LookupDriver {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
        fn info(&self) -> Info {
            Info {
                name: "lookup".into(),
                context_window: 64,
                prefill_step: 4,
                ..Info::default()
            }
        }
        fn reset(&mut self) -> Result<(), String> {
            self.log.lock().unwrap().resets += 1;
            Ok(())
        }
        fn prompt_chunk(&mut self, ids: &[u32], _last: bool) -> Result<(), String> {
            self.log.lock().unwrap().chunks.push(ids.to_vec());
            Ok(())
        }
        fn draw(
            &mut self,
            _sampling: Option<tensorfold_engine::sampling::Sampling>,
        ) -> Result<u32, String> {
            Ok(7)
        }
        fn advance(&mut self, _token: u32) -> Result<(), String> {
            Ok(())
        }
    }

    /// Port-added adaptation of upstream `core/lane_stream.zig:105 kept` /
    /// `core/lane_cache_queue.zig:57 lookup` to the direct serial host:
    /// a request opening with a kept prefix restores that state through the
    /// store (`qwen27_slots.zig:29 opening`) and prefills only the suffix;
    /// salted or mismatched prompts fall back to a fresh reset pass. The
    /// serial host has no lane `Stream`, so the test observes the restore
    /// call, the driver's reset count and the chunk slices.
    #[test]
    fn opening_looks_up_and_restores_a_kept_prefix_then_falls_back_when_it_misses() {
        let state = Arc::new(std::sync::Mutex::new(LookupFamilyState::default()));
        let mut store = Store::new(
            LookupFamily {
                inner: Arc::clone(&state),
            },
            crate::prompt_cache::Rules {
                warm: tensorfold_core::prompt_rules::Warm::On,
                min_prompt: 1,
                ..Default::default()
            },
            1 << 20,
        );
        let prompt = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
        assert!(store.keep(&prompt, 4, std::ptr::null_mut(), &[], &[]));
        assert_eq!(state.lock().unwrap().saved, vec![4]);

        let log = Arc::new(std::sync::Mutex::new(LookupDriverLog::default()));
        let host = Host::init(
            Box::new(LookupDriver {
                log: Arc::clone(&log),
            }),
            Some(store),
        )
        .unwrap();
        let sink = ReplySink::new();
        host.submit(
            1,
            Request {
                prompt: Box::leak(prompt.clone().into_boxed_slice()),
                max_tokens: 1,
                ..Request::default()
            },
            Box::new(sink.clone()),
        )
        .unwrap();
        assert_eq!(sink.wait(), Reason::Length);
        assert_eq!(state.lock().unwrap().restored, vec![4]);
        {
            let g = log.lock().unwrap();
            assert_eq!(g.resets, 0);
            assert_eq!(g.chunks, vec![vec![5u32, 6, 7, 8]]);
        }
        assert_eq!(sink.inner.lock().unwrap().prefilled_from, Some(4));

        // A salted request keys a different tenant: the unsalted entry misses,
        // the driver resets and the whole prompt prefills.
        let salted = ReplySink::new();
        host.submit(
            2,
            Request {
                prompt: Box::leak(prompt.into_boxed_slice()),
                max_tokens: 1,
                salted: true,
                cache_salt: 9,
                ..Request::default()
            },
            Box::new(salted.clone()),
        )
        .unwrap();
        assert_eq!(salted.wait(), Reason::Length);
        {
            let g = log.lock().unwrap();
            assert_eq!(g.resets, 1);
            assert_eq!(g.chunks[1..], [vec![1u32, 2, 3, 4], vec![5u32, 6, 7, 8]]);
        }
        assert_eq!(state.lock().unwrap().restored, vec![4]);

        // A prompt with no matching kept state resets fresh as well.
        let other = ReplySink::new();
        host.submit(
            3,
            Request {
                prompt: Box::leak(vec![9u32, 10].into_boxed_slice()),
                max_tokens: 1,
                ..Request::default()
            },
            Box::new(other.clone()),
        )
        .unwrap();
        assert_eq!(other.wait(), Reason::Length);
        {
            let g = log.lock().unwrap();
            assert_eq!(g.resets, 2);
            assert_eq!(g.chunks.last().unwrap(), &vec![9u32, 10]);
        }
        host.stop();
    }

    /// Port-added: the serial host wires a family's cache hooks into its
    /// serve walk — checkpoint candidate cutting/admission at a prompt chunk,
    /// keep-reply at a clean finish and release on a failed request
    /// (`qwen27_served.zig:109-120`, `qwen27_slots.zig:443`).
    #[test]
    fn cache_hooks_fire_for_checkpoint_keep_reply_and_release() {
        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let store = Store::new(
            NoSnap,
            crate::prompt_cache::Rules {
                min_prompt: 1,
                ..Default::default()
            },
            1 << 20,
        );
        let hooks: Box<dyn CacheHooks<NoSnap> + Send> = Box::new(RecordingHooks {
            calls: Arc::clone(&calls),
        });
        let host = Host::<NoSnap>::init_with_hooks(
            Box::new(HookedDriver {
                position: 0,
                fail_prompt: false,
            }),
            Some(store),
            Some(hooks),
        )
        .unwrap();
        let b = ReplySink::new();
        let request = Request {
            prompt: Box::leak(vec![1u32, 2, 3, 4, 5, 6, 7, 8].into_boxed_slice()),
            max_tokens: 2,
            ..Request::default()
        };
        host.submit(1, request, Box::new(b.clone())).unwrap();
        assert_eq!(b.wait(), Reason::Length);
        let seen = calls.lock().unwrap().clone();
        assert!(seen.contains(&("point".into(), 4)), "{seen:?}");
        assert!(seen.contains(&("checkpoint".into(), 4)), "{seen:?}");
        assert!(seen.contains(&("keep".into(), 9)), "{seen:?}");
        host.stop();

        // A failed request calls the release hook with the failure flag.
        let release_calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let store = Store::new(NoSnap, crate::prompt_cache::Rules::default(), 1 << 20);
        let hooks: Box<dyn CacheHooks<NoSnap> + Send> = Box::new(RecordingHooks {
            calls: Arc::clone(&release_calls),
        });
        let failing = Host::<NoSnap>::init_with_hooks(
            Box::new(HookedDriver {
                position: 0,
                fail_prompt: true,
            }),
            Some(store),
            Some(hooks),
        )
        .unwrap();
        let failed = ReplySink::new();
        failing
            .submit(
                2,
                Request {
                    prompt: Box::leak(vec![1u32, 2].into_boxed_slice()),
                    max_tokens: 1,
                    ..Request::default()
                },
                Box::new(failed.clone()),
            )
            .unwrap();
        assert_eq!(failed.wait(), Reason::Failed);
        let seen = release_calls.lock().unwrap().clone();
        assert!(seen.iter().any(|(name, _)| name == "release"), "{seen:?}");
        failing.stop();
    }

    /// Port-added: a serial host protects each queued request's kept prefix
    /// from the running request's keeps and opening reservation
    /// (`lane_cache_queue.zig:61`/`:167`), so the queued follow-up still
    /// resumes its state instead of being evicted. A blocking first request
    /// holds the worker while A and B queue; A's opening reservation and keeps
    /// need room B holds under a one-state budget. B resumes at its kept 8
    /// tokens after A finishes; A starts from 0.
    #[test]
    fn queued_serial_requests_keep_their_kept_prefixes_through_another_jobs_open_and_keeps() {
        let state = Arc::new(std::sync::Mutex::new(LookupFamilyState::default()));
        let rules = crate::prompt_cache::Rules {
            min_prompt: 0,
            min_gap: 0,
            ..Default::default()
        };
        let b_prompt: Vec<u32> = (100..116).collect();
        let mut store = Store::new(
            LookupFamily {
                inner: Arc::clone(&state),
            },
            rules,
            1024,
        );
        assert!(store.keep(&b_prompt[..8], 8, std::ptr::null_mut(), &[], &[]));
        assert_eq!(state.lock().unwrap().saved, vec![8]);

        let target = Target::new(false);
        let host = Host::init(Box::new(target.clone()), Some(store)).unwrap();
        let first = ReplySink::new();
        host.submit(
            1,
            Request {
                prompt: Box::leak(vec![1u32].into_boxed_slice()),
                max_tokens: 1,
                ..Request::default()
            },
            Box::new(first.clone()),
        )
        .unwrap();
        target.wait_blocked();
        let a_prompt: Vec<u32> = (200..216).collect();
        let a = ReplySink::new();
        host.submit(
            2,
            Request {
                prompt: Box::leak(a_prompt.into_boxed_slice()),
                max_tokens: 1,
                history_len: 8,
                ..Request::default()
            },
            Box::new(a.clone()),
        )
        .unwrap();
        let b = ReplySink::new();
        host.submit(
            3,
            Request {
                prompt: Box::leak(b_prompt.into_boxed_slice()),
                max_tokens: 1,
                ..Request::default()
            },
            Box::new(b.clone()),
        )
        .unwrap();
        target.unblock();
        assert_eq!(first.wait(), Reason::Length);
        assert_eq!(a.wait(), Reason::Length);
        assert_eq!(b.wait(), Reason::Length);
        assert_eq!(a.inner.lock().unwrap().prefilled_from, Some(0));
        assert_eq!(b.inner.lock().unwrap().prefilled_from, Some(8));
        assert!(state.lock().unwrap().restored.contains(&8));
        host.stop();
    }

    /// A `Send` host-memory family for the serial host's rows disk tier: its
    /// saved state owns its token words and its rows image is one 4-byte row a
    /// token (the same image layout as `lane_host_rows_test.rs`'s `Snaps`).
    #[derive(Clone)]
    struct DiskFamily {
        prompt: Arc<std::sync::Mutex<Vec<u32>>>,
        restored: Arc<std::sync::Mutex<Vec<u32>>>,
        dropped: Arc<std::sync::Mutex<Vec<u32>>>,
    }

    struct DiskSaved {
        at: u32,
        tokens: std::sync::Mutex<Vec<u32>>,
    }

    impl crate::prompt_cache::Snapshots for DiskFamily {
        fn bytes(&self, at: u32) -> u64 {
            64 + 4 * u64::from(at)
        }
        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            at: u32,
        ) -> Result<crate::prompt_cache::Saved, crate::prompt_cache::StoreError> {
            let log = self.prompt.lock().unwrap();
            let n = at as usize;
            if n > log.len() {
                return Err(crate::prompt_cache::StoreError::CopyFailed);
            }
            Ok(Box::new(DiskSaved {
                at,
                tokens: std::sync::Mutex::new(log[..n].to_vec()),
            }))
        }
        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            saved: &crate::prompt_cache::Saved,
        ) -> Result<(), crate::prompt_cache::StoreError> {
            let s = saved
                .downcast_ref::<DiskSaved>()
                .ok_or(crate::prompt_cache::StoreError::CopyFailed)?;
            self.restored.lock().unwrap().push(s.at);
            *self.prompt.lock().unwrap() = s.tokens.lock().unwrap().clone();
            Ok(())
        }
        fn drop_saved(&mut self, saved: crate::prompt_cache::Saved) {
            if let Some(s) = saved.downcast_ref::<DiskSaved>() {
                self.dropped.lock().unwrap().push(s.at);
            }
        }
        fn saved_ptr(_saved: &crate::prompt_cache::Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }
        fn rows_image(&mut self) -> Option<&mut dyn crate::rows_store::RowsImage> {
            Some(self)
        }
    }

    fn flat_tokens(tokens: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(tokens.len() * 4);
        for t in tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    fn unflat_tokens(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect()
    }

    impl crate::rows_store::RowsImage for DiskFamily {
        fn parts(
            &mut self,
            at: u32,
        ) -> Result<Vec<tensorfold_core::rows_image::Part>, crate::rows_store::Error> {
            Ok(vec![tensorfold_core::rows_image::Part {
                bytes: u64::from(at) * 4,
                row: 4,
                per: 1,
                window: 0,
            }])
        }
        fn gather(
            &mut self,
            saved: &crate::prompt_cache::Saved,
            ranges: &[tensorfold_core::rows_image::Range],
            out: &mut [u8],
        ) -> Result<(), crate::rows_store::Error> {
            let s = saved
                .downcast_ref::<DiskSaved>()
                .ok_or(crate::rows_store::Error::RowsRead)?;
            let flat = flat_tokens(&s.tokens.lock().unwrap());
            let mut o = 0usize;
            for r in ranges {
                let off = r.off as usize;
                let len = r.len as usize;
                if off + len > flat.len() || o + len > out.len() {
                    return Err(crate::rows_store::Error::RowsRead);
                }
                out[o..o + len].copy_from_slice(&flat[off..off + len]);
                o += len;
            }
            Ok(())
        }
        fn blank(
            &mut self,
            at: u32,
        ) -> Result<crate::prompt_cache::Saved, crate::rows_store::Error> {
            Ok(Box::new(DiskSaved {
                at,
                tokens: std::sync::Mutex::new(vec![0u32; at as usize]),
            }))
        }
        fn scatter(
            &mut self,
            saved: &crate::prompt_cache::Saved,
            ranges: &[tensorfold_core::rows_image::Range],
            input: &[u8],
        ) -> Result<(), crate::rows_store::Error> {
            let s = saved
                .downcast_ref::<DiskSaved>()
                .ok_or(crate::rows_store::Error::RowsRead)?;
            let mut tokens = s.tokens.lock().unwrap();
            let mut flat = flat_tokens(&tokens);
            let mut o = 0usize;
            for r in ranges {
                let off = r.off as usize;
                let len = r.len as usize;
                if off + len > flat.len() || o + len > input.len() {
                    return Err(crate::rows_store::Error::RowsRead);
                }
                flat[off..off + len].copy_from_slice(&input[o..o + len]);
                o += len;
            }
            *tokens = unflat_tokens(&flat);
            Ok(())
        }
    }

    fn disk_family(prompt: Vec<u32>) -> DiskFamily {
        DiskFamily {
            prompt: Arc::new(std::sync::Mutex::new(prompt)),
            restored: Arc::new(std::sync::Mutex::new(Vec::new())),
            dropped: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }

    fn disk_options(root: &str, identity: u64, lookahead: u32) -> crate::rows_store::Options {
        crate::rows_store::Options {
            sync_writes: true,
            root: root.to_string(),
            identity,
            cap: 1 << 26,
            floor: 0,
            daily: 1 << 28,
            lookahead,
            cadence: Some(crate::rows_cadence::Policy::default()),
            ..crate::rows_store::Options::default()
        }
    }

    /// A serial driver with a context wide enough for the disk-tier walks,
    /// recording each reset and prompt chunk slice.
    #[derive(Clone, Default)]
    struct DiskDriver {
        log: Arc<std::sync::Mutex<DiskDriverLog>>,
    }

    #[derive(Default)]
    struct DiskDriverLog {
        resets: u32,
        chunks: Vec<Vec<u32>>,
    }

    impl Driver for DiskDriver {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
        fn info(&self) -> Info {
            Info {
                name: "disk".into(),
                context_window: 4096,
                prefill_step: 256,
                ..Info::default()
            }
        }
        fn has_drafts(&self) -> bool {
            false
        }
        fn reset(&mut self) -> Result<(), String> {
            self.log.lock().unwrap().resets += 1;
            Ok(())
        }
        fn prompt_chunk(&mut self, ids: &[u32], _last: bool) -> Result<(), String> {
            self.log.lock().unwrap().chunks.push(ids.to_vec());
            Ok(())
        }
        fn draw(
            &mut self,
            _sampling: Option<tensorfold_engine::sampling::Sampling>,
        ) -> Result<u32, String> {
            Ok(7)
        }
        fn advance(&mut self, _token: u32) -> Result<(), String> {
            Ok(())
        }
    }

    fn disk_root(tag: &str) -> String {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-serial-host-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.to_string_lossy().into_owned()
    }

    /// Port-added: a serial host store lookup recalls and restores a kept state
    /// from the attached rows disk tier (`Store::begin_user` -> rows recall),
    /// then prefills only the suffix without resetting the driver.
    #[test]
    fn serial_host_lookup_restores_a_kept_state_from_the_disk_tier() {
        let root = disk_root("disk-restore");
        let tokens: Vec<u32> = (0..3000u32).map(|i| 17 + i % 997).collect();
        {
            let family = disk_family(tokens.clone());
            let mut store = Store::new(
                family,
                crate::prompt_cache::Rules {
                    min_prompt: 0,
                    ..Default::default()
                },
                1 << 30,
            );
            crate::rows_store::attach(&mut store, disk_options(&root, 733, 0)).unwrap();
            assert!(store.keep(&tokens, 2000, std::ptr::null_mut(), &[], &[]));
            assert_eq!(
                store.rows_drain(crate::rows_io::now_ns() + 30_000_000_000),
                0
            );
            assert_eq!(
                store
                    .disk
                    .as_ref()
                    .unwrap()
                    .states
                    .iter()
                    .filter(|s| s.at == 2000)
                    .count(),
                1
            );
        }
        let family = disk_family(tokens.clone());
        let mut store = Store::new(
            family.clone(),
            crate::prompt_cache::Rules {
                min_prompt: 0,
                ..Default::default()
            },
            1 << 30,
        );
        crate::rows_store::attach(&mut store, disk_options(&root, 733, 0)).unwrap();
        assert!(
            store
                .disk
                .as_ref()
                .unwrap()
                .states
                .iter()
                .any(|s| s.at == 2000),
            "the disk state catalog opens"
        );
        let expected_suffix = tokens[2000..].to_vec();
        let log = Arc::new(std::sync::Mutex::new(DiskDriverLog::default()));
        let host = Host::init(
            Box::new(DiskDriver {
                log: Arc::clone(&log),
            }),
            Some(store),
        )
        .unwrap();
        let sink = ReplySink::new();
        host.submit(
            1,
            Request {
                prompt: Box::leak(tokens.into_boxed_slice()),
                max_tokens: 1,
                ..Request::default()
            },
            Box::new(sink.clone()),
        )
        .unwrap();
        assert_eq!(sink.wait(), Reason::Length);
        assert_eq!(sink.inner.lock().unwrap().prefilled_from, Some(2000));
        assert_eq!(*family.restored.lock().unwrap(), vec![2000]);
        {
            let g = log.lock().unwrap();
            assert_eq!(g.resets, 0);
            let chunks: Vec<u32> = g.chunks.iter().flatten().copied().collect();
            assert_eq!(chunks, expected_suffix);
            assert_eq!(g.chunks[0].len(), 256);
        }
        host.stop();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Port-added: `Host::stop` flushes a rows disk tier's pending writes
    /// (`Store::rows_flush`) so a later store over the same folder finds the
    /// kept state on disk.
    #[test]
    fn serial_host_stop_flushes_pending_disk_tier_writes() {
        let root = disk_root("disk-stop");
        let tokens: Vec<u32> = (0..3000u32).map(|i| 23 + i % 991).collect();
        {
            let family = disk_family(tokens[..2000].to_vec());
            let mut store = Store::new(
                family,
                crate::prompt_cache::Rules {
                    min_prompt: 0,
                    ..Default::default()
                },
                1 << 30,
            );
            crate::rows_store::attach(&mut store, disk_options(&root, 734, 0)).unwrap();
            assert!(store.keep(&tokens[..2000], 2000, std::ptr::null_mut(), &[], &[]));
            assert!(store.disk.as_ref().unwrap().states.is_empty());
            let host = Host::init(Box::new(Target::new(true)), Some(store)).unwrap();
            host.stop();
        }
        let family = disk_family(tokens.clone());
        let mut store = Store::new(
            family,
            crate::prompt_cache::Rules {
                min_prompt: 0,
                ..Default::default()
            },
            1 << 30,
        );
        crate::rows_store::attach(&mut store, disk_options(&root, 734, 0)).unwrap();
        assert!(
            store
                .disk
                .as_ref()
                .unwrap()
                .states
                .iter()
                .any(|s| s.at == 2000),
            "Host::stop flushed the queued disk write"
        );
        let plan = store.begin(&tokens, 0, &[], &[], std::ptr::null_mut(), &[]);
        assert_eq!(plan.from, 2000);
        let _ = std::fs::remove_dir_all(&root);
    }
}
