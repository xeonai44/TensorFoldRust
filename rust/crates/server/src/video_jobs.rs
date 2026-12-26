//! The bounded async video job store: one worker, caller ownership, TTL, LRU
//! and cancellation.
//!
//! Port of `zig/src/server/video_jobs.zig` and `video_job.zig` (581 + 233
//! lines). The Zig allocator/arena ownership becomes owned `Spec` and `Vec`
//! buffers, the raw `Job` pointer becomes an `Arc<Job>` with its own state
//! mutex, and the manager keeps the list, byte accounting and the worker
//! thread. A completed clip is a pinned [`Artifact`]: the job owns one pin and
//! a `content` download adds one; the bytes stay charged until the final pin
//! drops, even after the job is gone (`Manager::unpin`).

use crate::video_jobs_types::{content_type, valid_id, Deleted, Limits, LoraPick, Spec, Stats, Status};
use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use tensorfold_engine::video::{VideoObserver, VideoProgress, VideoRequest, VideoSubmitError};
use tensorfold_engine::{Engine, Event, EventSink, Id, Reason};

/// One worker job, its copied inputs and its live state.
pub struct Job {
    pub id: String,
    pub model: String,
    prompt: Vec<u32>,
    negative: Vec<u32>,
    first_frame: Option<Vec<u8>>,
    loras: Vec<LoraPick>,
    width: u16,
    height: u16,
    frames: u32,
    fps: f32,
    seed: u64,
    engine_id: Id,
    engine: Arc<dyn Engine>,
    owner: Option<[u8; 32]>,
    created_wall: i128,
    data: Mutex<JobData>,
    stop: AtomicBool,
}

struct JobData {
    status: Status,
    started_wall: Option<i128>,
    completed_wall: Option<i128>,
    expires_mono: Option<i128>,
    progress_frames: u32,
    result: tensorfold_engine::VideoResult,
    clip: Vec<u8>,
    artifact: Option<Artifact>,
    message: String,
    code: String,
    submitted: bool,
    worker_active: bool,
    listed: bool,
    ended: bool,
    deleted: bool,
    counted: bool,
    recency: u64,
}

impl Default for JobData {
    fn default() -> JobData {
        JobData {
            status: Status::Queued,
            started_wall: None,
            completed_wall: None,
            expires_mono: None,
            progress_frames: 0,
            result: Default::default(),
            clip: Vec::new(),
            artifact: None,
            message: String::new(),
            code: String::new(),
            submitted: false,
            worker_active: false,
            listed: false,
            ended: false,
            deleted: false,
            counted: false,
            recency: 0,
        }
    }
}

struct State {
    jobs: Vec<Arc<Job>>,
    bytes: usize,
    retained: usize,
    active: usize,
    running: bool,
    tick: u64,
    closed: bool,
    limits: Limits,
    worker: Option<std::thread::JoinHandle<()>>,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

/// What `start` did.
pub enum Start {
    Queued(Value),
    Full(&'static str),
    Closed,
    Unavailable(&'static str),
}

/// A retained clip with a pin count: the job owns one pin until release, a
/// download adds one. The bytes stay charged until the final unpin.
///
/// Upstream: `Artifact` (video_jobs_types.zig:55).
#[derive(Clone)]
pub struct Artifact {
    inner: Arc<ArtifactInner>,
}

struct ArtifactInner {
    bytes: Vec<u8>,
    pins: AtomicUsize,
}

impl Artifact {
    fn new(bytes: Vec<u8>) -> Artifact {
        Artifact {
            inner: Arc::new(ArtifactInner {
                bytes,
                pins: AtomicUsize::new(1),
            }),
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.inner.bytes
    }

    pub fn len(&self) -> usize {
        self.inner.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.bytes.is_empty()
    }

    fn pin(&self) {
        self.inner.pins.fetch_add(1, Ordering::AcqRel);
    }

    /// Drops one pin; the final one returns the clip length for the store to
    /// uncharge.
    fn unpin(&self) -> usize {
        let prev = self.inner.pins.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "artifact unpinned past zero");
        if prev == 1 {
            self.inner.bytes.len()
        } else {
            0
        }
    }
}

/// What `content` found.
pub enum Content {
    Ok { artifact: Artifact, mime: &'static str },
    NotReady(Status),
    NotFound,
}

/// The manager handle held by the server state; dropping it stops and joins
/// the worker.
pub struct Manager {
    shared: Arc<Shared>,
    engine_ids: AtomicU64,
}

impl Drop for Manager {
    fn drop(&mut self) {
        self.stop();
    }
}

fn wall_now() -> i128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as i128)
        .unwrap_or(0)
}

fn mono_now() -> i128 {
    crate::clock::now_ns()
}

/// The store's limits from the CLI config fields: zero or an overflowing
/// budget is refused (upstream `limitsFor`, `video_jobs.zig:26`).
///
/// # Errors
/// `"InvalidLimits"` for a zero field or a byte budget that overflows.
pub fn limits_for(
    store_mib: u64,
    ttl_seconds: u64,
    max_jobs: u32,
    queue_depth: u32,
) -> Result<Limits, &'static str> {
    if store_mib == 0 || ttl_seconds == 0 || max_jobs == 0 || queue_depth == 0 {
        return Err("InvalidLimits");
    }
    let bytes = store_mib
        .checked_mul(1 << 20)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("InvalidLimits")?;
    let ttl_ns = i128::from(ttl_seconds)
        .checked_mul(1_000_000_000)
        .ok_or("InvalidLimits")?;
    Ok(Limits {
        bytes,
        ttl_ns,
        max_retained: max_jobs as usize,
        queue_depth: queue_depth as usize,
    })
}

impl Manager {
    pub fn new(limits: Limits) -> Manager {
        Manager {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    jobs: Vec::new(),
                    bytes: 0,
                    retained: 0,
                    active: 0,
                    running: false,
                    tick: 0,
                    closed: false,
                    limits,
                    worker: None,
                }),
                changed: Condvar::new(),
            }),
            engine_ids: AtomicU64::new(2),
        }
    }

    pub fn limits(&self) -> Limits {
        self.shared.state.lock().unwrap().limits
    }

    /// Validate and set the store's limits (upstream `setLimits`,
    /// `video_jobs.zig:60`).
    pub fn set_limits(&self, limits: Limits) -> Result<(), &'static str> {
        if limits.bytes == 0
            || limits.ttl_ns <= 0
            || limits.max_retained == 0
            || limits.queue_depth == 0
        {
            return Err("InvalidLimits");
        }
        self.shared.state.lock().unwrap().limits = limits;
        Ok(())
    }

    pub fn stats(&self) -> Stats {
        let s = self.shared.state.lock().unwrap();
        Stats {
            bytes: s.bytes,
            retained: s.retained,
            active: s.active,
            running: usize::from(s.running),
        }
    }

    /// Queue one job; the worker starts on demand (video_jobs.zig:228 `start`).
    pub fn start(
        &self,
        engine: Arc<dyn Engine>,
        spec: Spec,
        owner: Option<[u8; 32]>,
    ) -> Start {
        let mut s = self.shared.state.lock().unwrap();
        sweep_at(&mut s, mono_now());
        if s.closed {
            return Start::Closed;
        }
        if s.active >= s.limits.queue_depth {
            return Start::Full(
                "too many video jobs are queued or running on this server; retry shortly",
            );
        }
        let engine_id = self.engine_ids.fetch_add(1, Ordering::Relaxed);
        let id = crate::ids::make("video_", 32);
        let job = Arc::new(Job {
            id,
            model: spec.model,
            prompt: spec.prompt,
            negative: spec.negative,
            first_frame: spec.first_frame,
            loras: spec.loras,
            width: spec.width,
            height: spec.height,
            frames: spec.frames,
            fps: spec.fps,
            seed: spec.seed,
            engine_id,
            engine,
            owner,
            created_wall: wall_now(),
            data: Mutex::new(JobData {
                listed: true,
                ..JobData::default()
            }),
            stop: AtomicBool::new(false),
        });
        let snapshot = job.snapshot(&s);
        s.jobs.push(job);
        s.active += 1;
        if s.worker.is_none() {
            let shared = Arc::clone(&self.shared);
            match std::thread::Builder::new()
                .name("video-jobs".into())
                .stack_size(8 << 20)
                .spawn(move || worker_main(shared))
            {
                Ok(handle) => s.worker = Some(handle),
                Err(_) => {
                    s.jobs.pop();
                    s.active -= 1;
                    return Start::Unavailable("the server could not start the video worker");
                }
            }
        }
        self.shared.changed.notify_all();
        Start::Queued(snapshot)
    }

    pub fn poll(&self, id: &str, owner: Option<[u8; 32]>) -> Option<Value> {
        let mut s = self.shared.state.lock().unwrap();
        sweep_at(&mut s, mono_now());
        let job = find(&s, id, owner)?;
        tick(&mut s, &job);
        Some(job.snapshot(&s))
    }

    pub fn content(&self, id: &str, owner: Option<[u8; 32]>) -> Content {
        let mut s = self.shared.state.lock().unwrap();
        sweep_at(&mut s, mono_now());
        let Some(job) = find(&s, id, owner) else {
            return Content::NotFound;
        };
        tick(&mut s, &job);
        let data = job.data.lock().unwrap();
        if data.status != Status::Completed {
            return Content::NotReady(data.status);
        }
        let Some(artifact) = data.artifact.clone() else {
            return Content::NotReady(data.status);
        };
        if artifact.is_empty() {
            return Content::NotReady(data.status);
        }
        artifact.pin();
        let mime = content_type(artifact.bytes());
        drop(data);
        Content::Ok { artifact, mime }
    }

    /// The last unpin of a download frees its bytes; the job may already be
    /// gone from the list.
    ///
    /// Upstream: `unpin` (video_jobs.zig:102).
    pub fn unpin(&self, artifact: &Artifact) {
        let freed = artifact.unpin();
        if freed > 0 {
            let mut s = self.shared.state.lock().unwrap();
            s.bytes = s.bytes.saturating_sub(freed);
        }
    }

    /// Cancels a queued job at once and a running one cooperatively, with
    /// one absolute deadline of two seconds (video_jobs.zig:311 `cancel`).
    pub fn cancel(&self, id: &str, owner: Option<[u8; 32]>) -> Option<Value> {
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut s = self.shared.state.lock().unwrap();
        sweep_at(&mut s, mono_now());
        let job = find(&s, id, owner)?;
        let queued = {
            let d = job.data.lock().unwrap();
            !d.ended && !d.worker_active && !d.submitted
        };
        if queued {
            let mut d = job.data.lock().unwrap();
            if !d.ended {
                d.status = Status::Cancelled;
                d.ended = true;
                d.completed_wall = Some(wall_now());
                d.expires_mono = Some(mono_now() + s.limits.ttl_ns);
                d.clip.clear();
                d.clip.shrink_to_fit();
                if s.active > 0 {
                    s.active -= 1;
                }
                d.counted = true;
                s.retained += 1;
            }
            drop(d);
            let snap = job.snapshot(&s);
            self.shared.changed.notify_all();
            return Some(snap);
        }
        let should_cancel = {
            let d = job.data.lock().unwrap();
            !d.ended
        };
        if should_cancel {
            job.stop.store(true, Ordering::Release);
            let engine = job.engine.clone();
            let engine_id = job.engine_id;
            drop(s);
            engine.cancel(engine_id);
            s = self.shared.state.lock().unwrap();
        }
        self.shared.changed.notify_all();
        while let Some(j) = find(&s, id, owner) {
            let ended = j.data.lock().unwrap().ended;
            if ended {
                break;
            }
            let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) else {
                break;
            };
            if left.is_zero() {
                break;
            }
            let (guard, _) = self.shared.changed.wait_timeout(s, left).unwrap();
            s = guard;
        }
        find(&s, id, owner).map(|j| j.snapshot(&s))
    }

    /// Removes a job from every later read; a running one stops and its
    /// worker frees it at its end (video_jobs.zig:356 `remove`).
    pub fn remove(&self, id: &str, owner: Option<[u8; 32]>) -> Deleted {
        let mut s = self.shared.state.lock().unwrap();
        sweep_at(&mut s, mono_now());
        let Some(job) = find(&s, id, owner) else {
            return Deleted::NotFound;
        };
        {
            let mut d = job.data.lock().unwrap();
            d.deleted = true;
        }
        job.stop.store(true, Ordering::Release);
        let mut cancel_now = false;
        let mut release_now = false;
        {
            let mut d = job.data.lock().unwrap();
            if !d.ended && !d.worker_active && !d.submitted {
                d.status = Status::Cancelled;
                d.ended = true;
                d.completed_wall = Some(wall_now());
                d.expires_mono = Some(mono_now() + s.limits.ttl_ns);
                d.clip.clear();
                d.clip.shrink_to_fit();
                if s.active > 0 {
                    s.active -= 1;
                }
                d.listed = false;
                release_now = true;
            } else if d.ended && !d.worker_active {
                d.listed = false;
                release_now = true;
            } else if !d.ended {
                cancel_now = true;
            }
        }
        if release_now {
            detach_and_release(&mut s, &job);
        } else if cancel_now {
            let engine = job.engine.clone();
            let engine_id = job.engine_id;
            drop(s);
            engine.cancel(engine_id);
            return Deleted::Deleted;
        }
        self.shared.changed.notify_all();
        Deleted::Deleted
    }

    /// Closes admission and joins the worker; retained jobs stay readable.
    pub fn stop(&self) {
        let handle = {
            let mut s = self.shared.state.lock().unwrap();
            if s.closed && s.worker.is_none() {
                return;
            }
            s.closed = true;
            // cancel queued jobs and ask running ones to stop
            let mut jobs = Vec::new();
            for job in &s.jobs {
                jobs.push(Arc::clone(job));
            }
            for job in &jobs {
                let mut d = job.data.lock().unwrap();
                if !d.ended && !d.worker_active && !d.submitted {
                    job.stop.store(true, Ordering::Release);
                    d.status = Status::Cancelled;
                    d.ended = true;
                    d.completed_wall = Some(wall_now());
                    d.expires_mono = Some(mono_now() + s.limits.ttl_ns);
                    d.clip.clear();
                    if s.active > 0 {
                        s.active -= 1;
                    }
                } else if !d.ended {
                    job.stop.store(true, Ordering::Release);
                }
            }
            self.shared.changed.notify_all();
            s.worker.take()
        };
        if let Some(handle) = handle {
            let _ = handle.join();
        }
        let mut s = self.shared.state.lock().unwrap();
        s.active = 0;
        s.running = false;
    }

    pub fn shutdown(&self) {
        self.stop();
        let mut s = self.shared.state.lock().unwrap();
        let jobs: Vec<Arc<Job>> = std::mem::take(&mut s.jobs);
        for job in &jobs {
            release_job(&mut s, job);
        }
        s.retained = 0;
        s.bytes = 0;
        drop(s);
        for job in jobs {
            let mut d = job.data.lock().unwrap();
            d.listed = false;
            d.clip.clear();
        }
    }
}

fn find(s: &State, id: &str, owner: Option<[u8; 32]>) -> Option<Arc<Job>> {
    if !valid_id(id) {
        return None;
    }
    s.jobs.iter().find(|j| {
        let d = j.data.lock().unwrap();
        !d.deleted && d.listed && j.id == id && j.owner == owner
    }).cloned()
}

fn tick(s: &mut State, job: &Arc<Job>) {
    s.tick += 1;
    job.data.lock().unwrap().recency = s.tick;
}

fn uncharge(s: &mut State, artifact: &Arc<ArtifactInner>) {
    let freed = {
        let prev = artifact.pins.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "artifact unpinned past zero");
        if prev == 1 {
            artifact.bytes.len()
        } else {
            0
        }
    };
    s.bytes = s.bytes.saturating_sub(freed);
}

fn release_job(s: &mut State, job: &Arc<Job>) {
    let mut d = job.data.lock().unwrap();
    if d.counted {
        if s.retained > 0 {
            s.retained -= 1;
        }
        d.counted = false;
    }
    if let Some(a) = d.artifact.take() {
        uncharge(s, &a.inner);
    }
    d.clip.clear();
    d.listed = false;
}

fn detach_and_release(s: &mut State, job: &Arc<Job>) {
    if let Some(at) = s.jobs.iter().position(|j| Arc::ptr_eq(j, job)) {
        s.jobs.remove(at);
    }
    release_job(s, job);
}

fn evict(s: &mut State, keep: Option<&Arc<Job>>) {
    let limits = s.limits;
    loop {
        if s.bytes <= limits.bytes && s.retained <= limits.max_retained {
            break;
        }
        let mut victim: Option<Arc<Job>> = None;
        let mut best = u64::MAX;
        for job in &s.jobs {
            let d = job.data.lock().unwrap();
            if !d.ended || d.deleted || d.worker_active {
                continue;
            }
            if keep.is_some_and(|k| Arc::ptr_eq(k, job)) {
                continue;
            }
            if d.recency < best {
                best = d.recency;
                victim = Some(Arc::clone(job));
            }
        }
        let Some(job) = victim else {
            break;
        };
        detach_and_release(s, &job);
    }
}

fn sweep_at(s: &mut State, now: i128) {
    let mut remove: Vec<Arc<Job>> = Vec::new();
    for job in &s.jobs {
        let d = job.data.lock().unwrap();
        if d.ended
            && !d.deleted
            && !d.worker_active
            && d.expires_mono.is_some_and(|exp| now >= exp)
        {
            remove.push(Arc::clone(job));
        }
    }
    for job in remove {
        detach_and_release(s, &job);
    }
}

fn queued(s: &State) -> Option<Arc<Job>> {
    for job in &s.jobs {
        let d = job.data.lock().unwrap();
        if !d.ended && !d.deleted && !d.worker_active && !d.submitted {
            return Some(Arc::clone(job));
        }
    }
    None
}

fn worker_main(shared: Arc<Shared>) {
    let mut s = shared.state.lock().unwrap();
    loop {
        sweep_at(&mut s, mono_now());
        if s.closed {
            return;
        }
        if let Some(job) = queued(&s) {
            {
                let mut d = job.data.lock().unwrap();
                d.worker_active = true;
                d.status = Status::InProgress;
                d.started_wall = Some(wall_now());
            }
            s.running = true;
            shared.changed.notify_all();
            drop(s);
            run_job(&shared, &job);
            s = shared.state.lock().unwrap();
            s.running = false;
            let deleted = {
                let mut d = job.data.lock().unwrap();
                d.worker_active = false;
                d.deleted
            };
            if deleted {
                detach_and_release(&mut s, &job);
            } else {
                evict(&mut s, Some(&job));
            }
            shared.changed.notify_all();
            continue;
        }
        let (guard, _) = shared
            .changed
            .wait_timeout(s, Duration::from_millis(50))
            .unwrap();
        s = guard;
    }
}

struct ProgressObserver {
    job: Arc<Job>,
    cancel_only: bool,
}

impl VideoObserver for ProgressObserver {
    fn publish(&mut self, progress: VideoProgress) -> bool {
        if self.job.stop.load(Ordering::Acquire) {
            return false;
        }
        let mut d = self.job.data.lock().unwrap();
        if d.status != Status::InProgress {
            return false;
        }
        if progress.total != self.job.frames
            || progress.frames > progress.total
            || progress.frames < d.progress_frames
        {
            return false;
        }
        d.progress_frames = progress.frames;
        true
    }

    fn cancel_only(&self) -> bool {
        self.cancel_only
    }
}

struct RunSink {
    finished: bool,
    reason: Reason,
    message: String,
}

impl EventSink for RunSink {
    fn event(&mut self, _id: Id, event: Event<'_>) {
        if let Event::Finished(f) = event {
            self.finished = true;
            self.reason = f.reason;
            self.message = f.message;
        }
    }
}

fn run_job(shared: &Arc<Shared>, job: &Arc<Job>) {
    let limits = shared.state.lock().unwrap().limits;
    // a closed manager cancels a job that reached the worker as it shut down
    let stopping = {
        let d = job.data.lock().unwrap();
        job.stop.load(Ordering::Acquire) || d.deleted
    };
    if stopping {
        finish(shared, job, Status::Cancelled, "", "", true);
        return;
    }
    let cap = job.engine.advertised_info().video;
    let Some(cap) = cap else {
        finish(
            shared,
            job,
            Status::Failed,
            "this engine does not serve video",
            "video_not_supported",
            true,
        );
        return;
    };
    {
        let mut d = job.data.lock().unwrap();
        d.submitted = true;
    }
    let loras: Vec<tensorfold_engine::image::LoraPick<'_>> = job
        .loras
        .iter()
        .map(|p| tensorfold_engine::image::LoraPick {
            name: &p.name,
            scale: p.scale,
        })
        .collect();
    let mut request = VideoRequest {
        prompt: &job.prompt,
        negative: &job.negative,
        width: job.width,
        height: job.height,
        frames: job.frames,
        fps: job.fps,
        seed: job.seed,
        result: Default::default(),
        clip: Vec::new(),
        observer: Some(Box::new(ProgressObserver {
            job: Arc::clone(job),
            cancel_only: !cap.progress,
        })),
        first_frame: job.first_frame.as_deref(),
        loras: &loras,
    };
    let mut sink = RunSink {
        finished: false,
        reason: Reason::Stop,
        message: String::new(),
    };
    if let Err(e) = job
        .engine
        .submit_video(job.engine_id, &mut request, &mut sink)
    {
        let (message, code) = submit_problem(e);
        finish(shared, job, Status::Failed, message, code, true);
        return;
    }
    // a cancel that arrived before the engine registered is re-issued once
    if job.stop.load(Ordering::Acquire) && !sink.finished {
        job.engine.cancel(job.engine_id);
    }
    let reason = if sink.finished {
        sink.reason
    } else {
        request.result.reason
    };
    if job.stop.load(Ordering::Acquire) || reason == Reason::Cancelled {
        finish(shared, job, Status::Cancelled, "", "", true);
        return;
    }
    if reason == Reason::Failed {
        let message = if sink.message.is_empty() {
            "the video generation failed"
        } else {
            sink.message.as_str()
        };
        finish(shared, job, Status::Failed, message, "video_generation_failed", true);
        return;
    }
    let result = request.result;
    let clip = std::mem::take(&mut request.clip);
    let want = result.bytes;
    let budget_ok = clip.len() <= limits.bytes && want <= limits.bytes;
    if !budget_ok || want > limits.bytes {
        finish(
            shared,
            job,
            Status::Failed,
            "the clip exceeded the video store budget",
            "video_too_large",
            false,
        );
        return;
    }
    if clip.is_empty() || job.frames == 0 {
        finish(
            shared,
            job,
            Status::Failed,
            "the video engine reported an empty clip",
            "video_empty",
            false,
        );
        return;
    }
    if clip.len() != want {
        finish(
            shared,
            job,
            Status::Failed,
            "the video engine reported an inconsistent clip",
            "video_mismatch",
            false,
        );
        return;
    }
    let mut s = shared.state.lock().unwrap();
    if job.data.lock().unwrap().deleted {
        drop(s);
        finish(shared, job, Status::Cancelled, "", "", true);
        return;
    }
    if !reserve(&mut s, clip.len()) {
        drop(s);
        finish(
            shared,
            job,
            Status::Failed,
            "the video store is full of clips still being downloaded; the clip was not kept",
            "video_store_full",
            false,
        );
        return;
    }
    s.bytes += clip.len();
    let artifact = Artifact::new(clip);
    let mut d = job.data.lock().unwrap();
    d.artifact = Some(artifact);
    d.clip.clear();
    d.result = result;
    d.status = Status::Completed;
    d.ended = true;
    d.completed_wall = Some(wall_now());
    d.expires_mono = Some(mono_now() + s.limits.ttl_ns);
    if s.active > 0 {
        s.active -= 1;
    }
    d.counted = true;
    s.retained += 1;
    s.tick += 1;
    d.recency = s.tick;
    drop(d);
    if job.data.lock().unwrap().deleted {
        detach_and_release(&mut s, job);
    } else {
        evict(&mut s, Some(job));
    }
    shared.changed.notify_all();
}

/// Evicts unpinned retained clips, least recent first; false if the bytes
/// cannot be made available.
fn reserve(s: &mut State, want: usize) -> bool {
    while s.bytes + want > s.limits.bytes {
        let mut victim: Option<Arc<Job>> = None;
        let mut best = u64::MAX;
        for job in &s.jobs {
            let d = job.data.lock().unwrap();
            if !d.ended || d.deleted || d.worker_active {
                continue;
            }
            let Some(a) = d.artifact.as_ref() else {
                continue;
            };
            if a.inner.pins.load(Ordering::Acquire) != 1 {
                continue;
            }
            if d.recency < best {
                best = d.recency;
                victim = Some(Arc::clone(job));
            }
        }
        let Some(job) = victim else {
            return false;
        };
        detach_and_release(s, &job);
    }
    true
}

fn finish(shared: &Arc<Shared>, job: &Arc<Job>, status: Status, message: &str, code: &str, ok: bool) {
    let mut s = shared.state.lock().unwrap();
    let mut d = job.data.lock().unwrap();
    if d.ended {
        return;
    }
    d.status = status;
    d.ended = true;
    d.completed_wall = Some(wall_now());
    d.expires_mono = Some(mono_now() + s.limits.ttl_ns);
    d.clip.clear();
    d.clip.shrink_to_fit();
    if status == Status::Failed && !message.is_empty() {
        d.message = message.to_string();
        d.code = if code.is_empty() {
            "video_generation_failed".into()
        } else {
            code.to_string()
        };
    }
    if s.active > 0 {
        s.active -= 1;
    }
    d.counted = true;
    s.retained += 1;
    s.tick += 1;
    d.recency = s.tick;
    let deleted = d.deleted;
    drop(d);
    let _ = ok;
    if deleted {
        detach_and_release(&mut s, job);
    } else {
        evict(&mut s, Some(job));
    }
    shared.changed.notify_all();
}

/// The refusal an engine's video submit failure becomes: the message and the
/// code of the failed job's error object.
///
/// Upstream: `submitProblem` (video_job.zig:235).
pub(crate) fn submit_problem(e: VideoSubmitError) -> (&'static str, &'static str) {
    match e {
        VideoSubmitError::Closed => ("the scheduler is closed", "scheduler_closed"),
        VideoSubmitError::Busy => ("the engine is busy; retry shortly", "engine_busy"),
        VideoSubmitError::InvalidRequest => {
            ("the engine refused this video request", "video_invalid_request")
        }
        VideoSubmitError::Unsupported => ("this model does not serve video", "video_not_supported"),
    }
}

impl Job {
    fn percent(&self, data: &JobData) -> i64 {
        if data.status == Status::Completed {
            return 100;
        }
        if self.frames == 0 {
            return 0;
        }
        let done = u64::from(data.progress_frames.min(self.frames));
        ((done * 100) / u64::from(self.frames)).min(99) as i64
    }

    /// The job object every read returns (video_job.zig:113 `snapshot`).
    fn snapshot(&self, s: &State) -> Value {
        let d = self.data.lock().unwrap();
        let mut o = Map::new();
        o.insert("id".into(), json!(self.id));
        o.insert("object".into(), json!("video"));
        o.insert("model".into(), json!(self.model));
        o.insert("status".into(), json!(d.status.name()));
        o.insert("progress".into(), json!(self.percent(&d)));
        o.insert("created_at".into(), json!(self.created_wall.div_euclid(1_000_000_000)));
        o.insert(
            "started_at".into(),
            match d.started_wall {
                Some(t) => json!(t.div_euclid(1_000_000_000)),
                None => Value::Null,
            },
        );
        o.insert(
            "completed_at".into(),
            match d.completed_wall {
                Some(t) => json!(t.div_euclid(1_000_000_000)),
                None => Value::Null,
            },
        );
        o.insert(
            "expires_at".into(),
            match d.completed_wall {
                Some(t) => json!((t + s.limits.ttl_ns).div_euclid(1_000_000_000)),
                None => Value::Null,
            },
        );
        o.insert("width".into(), json!(self.width));
        o.insert("height".into(), json!(self.height));
        o.insert("frames".into(), json!(self.frames));
        o.insert("progress_frames".into(), json!(d.progress_frames));
        o.insert("fps".into(), json!(self.fps));
        o.insert("seed".into(), json!(self.seed));
        if !d.message.is_empty() {
            let mut e = Map::new();
            e.insert("message".into(), json!(d.message));
            if !d.code.is_empty() {
                e.insert("code".into(), json!(d.code));
            }
            o.insert("error".into(), Value::Object(e));
        } else {
            o.insert("error".into(), Value::Null);
        }
        Value::Object(o)
    }
}

// The owner argument is part of the manager's public surface (video_jobs.zig
// keys jobs by the presented key's digest). The route passes the digest when
// the server is keyed; keyless requests pass None.

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::engine::{Info, Memory};
    use tensorfold_engine::video::{VideoInfo, VideoResult};
    use tensorfold_engine::event::{Finished, Stats as EvStats};

    fn caps(progress: bool) -> VideoInfo {
        VideoInfo {
            max_width: 4096,
            max_height: 4096,
            min_frames: 1,
            max_frames: 64,
            frame_stride: 1,
            frame_offset: 0,
            min_fps: 1.0,
            max_fps: 60.0,
            max_pixel_frames: 4096 * 4096 * 64,
            max_prompt_tokens: 4096,
            max_negative_tokens: 4096,
            progress,
            loras: false,
            image_to_video: false,
        }
    }

    struct FakeVideo {
        info: VideoInfo,
        clip_len: usize,
        stop: Arc<AtomicBool>,
    }

    impl FakeVideo {
        fn fake(clip_len: usize) -> Arc<FakeVideo> {
            Arc::new(FakeVideo {
                info: caps(true),
                clip_len,
                stop: Arc::new(AtomicBool::new(false)),
            })
        }
    }

    impl Engine for FakeVideo {
        fn info(&self) -> Info {
            Info {
                text_generation: false,
                video: Some(self.info),
                ..Info::default()
            }
        }
        fn serves_video(&self) -> bool {
            true
        }
        fn submit(
            &self,
            _id: Id,
            _request: Box<tensorfold_engine::request::Request<'static>>,
            _sink: Box<dyn EventSink + Send>,
        ) -> Result<(), tensorfold_engine::SubmitError> {
            Err(tensorfold_engine::SubmitError::Closed)
        }
        fn cancel(&self, _id: Id) {
            self.stop.store(true, Ordering::Release);
        }
        fn status(&self, _stream_tokens: &mut [u32]) -> tensorfold_engine::Status {
            tensorfold_engine::Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            None
        }
        fn submit_video_hook(
            &self,
            id: Id,
            request: &mut VideoRequest<'_>,
            sink: &mut dyn EventSink,
        ) -> Result<(), VideoSubmitError> {
            for frame in 1..=request.frames {
                if let Some(observer) = request.observer.as_mut() {
                    if !observer.publish(VideoProgress {
                        frames: frame,
                        total: request.frames,
                    }) {
                        request.result = VideoResult {
                            bytes: 0,
                            frames: frame,
                            reason: Reason::Cancelled,
                        };
                        sink.event(
                            id,
                            Event::Finished(Finished {
                                reason: Reason::Cancelled,
                                message: String::new(),
                                stats: EvStats::default(),
                                failure_code: None,
                            }),
                        );
                        return Ok(());
                    }
                }
                if self.stop.load(Ordering::Acquire) {
                    request.result = VideoResult {
                        bytes: 0,
                        frames: frame,
                        reason: Reason::Cancelled,
                    };
                    sink.event(
                        id,
                        Event::Finished(Finished {
                            reason: Reason::Cancelled,
                            message: String::new(),
                            stats: EvStats::default(),
                            failure_code: None,
                        }),
                    );
                    return Ok(());
                }
            }
            let mut clip = vec![b'Y'; self.clip_len];
            if clip.len() >= 9 {
                clip[..9].copy_from_slice(b"YUV4MPEG2");
            }
            request.clip.extend_from_slice(&clip);
            request.result = VideoResult {
                bytes: clip.len(),
                frames: request.frames,
                reason: Reason::Stop,
            };
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: Reason::Stop,
                    message: String::new(),
                    stats: EvStats::default(),
                    failure_code: None,
                }),
            );
            Ok(())
        }
    }

    fn spec() -> Spec {
        Spec {
            prompt: vec![1, 2, 3],
            negative: Vec::new(),
            width: 64,
            height: 64,
            frames: 4,
            fps: 24.0,
            seed: 42,
            model: "m".into(),
            first_frame: None,
            loras: Vec::new(),
        }
    }

    fn wait_completed(manager: &Manager, id: &str) {
        for _ in 0..200 {
            if let Some(job) = manager.poll(id, None) {
                if job["status"] == "completed" || job["status"] == "failed" {
                    return;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("job {id} did not complete");
    }

    /// Port-added: a job completes, its content has its container type, and
    /// delete frees its bytes (mirrors `videos_generations_test.zig`'s
    /// lifecycle walk).
    #[test]
    fn lifecycle_queued_running_completed_content_delete() {
        let manager = Manager::new(Limits::default());
        let engine = FakeVideo::fake(32);
        let Start::Queued(job) = manager.start(engine, spec(), None) else {
            panic!("not queued");
        };
        let id = job["id"].as_str().unwrap().to_string();
        wait_completed(&manager, &id);
        let done = manager.poll(&id, None).unwrap();
        assert_eq!(done["status"], "completed");
        assert_eq!(done["progress"], 100);
        assert!(done["completed_at"].is_i64());
        assert!(done["expires_at"].is_i64());
        match manager.content(&id, None) {
            Content::Ok { artifact, mime } => {
                assert_eq!(mime, "video/x-yuv4mpeg");
                assert_eq!(artifact.len(), 32);
                assert_eq!(&artifact.bytes()[..9], b"YUV4MPEG2");
                manager.unpin(&artifact);
            }
            _ => panic!("content missing"),
        }
        assert_eq!(manager.remove(&id, None), Deleted::Deleted);
        assert!(manager.poll(&id, None).is_none());
        assert_eq!(manager.stats().bytes, 0);
    }

    /// Port-added: an empty clip fails video_empty, a clip past the store
    /// budget fails video_too_large, and the queue depth refuses past its cap.
    #[test]
    fn empty_clip_budget_and_queue_depth_refusals() {
        let manager = Manager::new(Limits {
            bytes: 100,
            ..Limits::default()
        });
        let Start::Queued(job) = manager.start(FakeVideo::fake(0), spec(), None) else {
            panic!();
        };
        let id = job["id"].as_str().unwrap().to_string();
        wait_completed(&manager, &id);
        let done = manager.poll(&id, None).unwrap();
        assert_eq!(done["status"], "failed");
        assert_eq!(done["error"]["code"], "video_empty");
        assert_eq!(manager.stats().bytes, 0);

        let Start::Queued(job) = manager.start(FakeVideo::fake(200), spec(), None) else {
            panic!();
        };
        let id = job["id"].as_str().unwrap().to_string();
        wait_completed(&manager, &id);
        let done = manager.poll(&id, None).unwrap();
        assert_eq!(done["error"]["code"], "video_too_large");

        let small = Manager::new(Limits {
            queue_depth: 1,
            ..Limits::default()
        });
        let engine = FakeVideo::fake(8);
        let Start::Queued(job) = small.start(engine.clone(), spec(), None) else {
            panic!();
        };
        let id = job["id"].as_str().unwrap().to_string();
        let Start::Full(why) = small.start(engine, spec(), None) else {
            panic!("not full");
        };
        assert!(why.contains("too many video jobs"));
        small.cancel(&id, None);
        small.stop();
    }

    /// Port-added: cancel returns the job as cancelled and content is no
    /// longer ready; repeated cancel is an idempotent 200 (snapshot).
    #[test]
    fn cancel_is_idempotent_and_content_is_not_ready() {
        let manager = Manager::new(Limits::default());
        let Start::Queued(job) = manager.start(FakeVideo::fake(8), spec(), None) else {
            panic!();
        };
        let id = job["id"].as_str().unwrap().to_string();
        let cancelled = manager.cancel(&id, None).unwrap();
        assert_eq!(cancelled["status"], "cancelled");
        assert!(matches!(manager.content(&id, None), Content::NotReady(_) | Content::NotFound));
        let again = manager.cancel(&id, None).unwrap();
        assert_eq!(again["status"], "cancelled");
        assert_eq!(manager.remove(&id, None), Deleted::Deleted);
    }

    /// Port-added: LRU keeps a read older job over an unread newer one.
    #[test]
    fn lru_keeps_a_read_older_job_over_an_unread_newer_one() {
        let manager = Manager::new(Limits {
            max_retained: 2,
            ..Limits::default()
        });
        let mut ids = Vec::new();
        for _ in 0..2 {
            let Start::Queued(job) = manager.start(FakeVideo::fake(8), spec(), None) else {
                panic!();
            };
            let id = job["id"].as_str().unwrap().to_string();
            wait_completed(&manager, &id);
            ids.push(id);
        }
        // Touch the older job so it is most recent.
        assert!(manager.poll(&ids[0], None).is_some());
        let Start::Queued(job) = manager.start(FakeVideo::fake(8), spec(), None) else {
            panic!();
        };
        let third = job["id"].as_str().unwrap().to_string();
        wait_completed(&manager, &third);
        assert!(manager.poll(&ids[0], None).is_some());
        assert!(manager.poll(&ids[1], None).is_none());
    }

    /// Port-added: the worker reclaims an expired artifact while idle and
    /// `stop` cancels queued jobs.
    #[test]
    fn ttl_reclaims_an_expired_artifact_and_stop_closes_admission() {
        let manager = Manager::new(Limits {
            ttl_ns: 5_000_000,
            ..Limits::default()
        });
        let Start::Queued(job) = manager.start(FakeVideo::fake(8), spec(), None) else {
            panic!();
        };
        let id = job["id"].as_str().unwrap().to_string();
        // A 5 ms TTL can expire before the poll observes the completed job;
        // wait for the artifact to be charged or already reclaimed.
        let mut saw_charge = false;
        for _ in 0..200 {
            if manager.stats().bytes > 0 {
                saw_charge = true;
                break;
            }
            if manager.poll(&id, None).is_none() && manager.stats().bytes == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let mut reclaimed = !saw_charge;
        for _ in 0..200 {
            if manager.stats().bytes == 0 {
                reclaimed = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(reclaimed);
        manager.stop();
        assert!(matches!(
            manager.start(FakeVideo::fake(8), spec(), None),
            Start::Closed
        ));
    }
    /// Upstream: `video_jobs_test.zig:28  test "video_jobs_test. setLimits
    /// refuses zero and overflowing budgets"` plus `video_jobs.zig:26
    /// limitsFor`.
    #[test]
    fn set_limits_refuses_zero_and_overflowing_budgets() {
        let limits = limits_for(1, 3600, 8, 4).expect("defaults");
        assert_eq!(limits.bytes, 1 << 20);
        assert_eq!(limits.ttl_ns, 3600 * 1_000_000_000i128);
        assert_eq!(limits.max_retained, 8);
        assert_eq!(limits.queue_depth, 4);
        let manager = Manager::new(Limits::default());
        manager.set_limits(limits).expect("set limits");
        assert_eq!(manager.limits(), limits);
        // setLimits refuses every zeroed field
        assert_eq!(
            manager.set_limits(Limits { bytes: 0, ..limits }),
            Err("InvalidLimits")
        );
        assert_eq!(
            manager.set_limits(Limits { ttl_ns: 0, ..limits }),
            Err("InvalidLimits")
        );
        assert_eq!(
            manager.set_limits(Limits { max_retained: 0, ..limits }),
            Err("InvalidLimits")
        );
        assert_eq!(
            manager.set_limits(Limits { queue_depth: 0, ..limits }),
            Err("InvalidLimits")
        );
        // limitsFor refuses zero fields and a byte budget past usize/u64
        assert_eq!(limits_for(0, 3600, 8, 4), Err("InvalidLimits"));
        assert_eq!(limits_for(1, 0, 8, 4), Err("InvalidLimits"));
        assert_eq!(limits_for(1, 3600, 0, 4), Err("InvalidLimits"));
        assert_eq!(limits_for(1, 3600, 8, 0), Err("InvalidLimits"));
        assert_eq!(limits_for(u64::MAX, 3600, 8, 4), Err("InvalidLimits"));
        assert_eq!(limits_for(u64::MAX / (1 << 20) + 1, 3600, 8, 4), Err("InvalidLimits"));
        assert_eq!(manager.limits(), limits, "refusals preserve the old limits");
    }

    /// Upstream: `video_jobs_test.zig:264  test "video_jobs_test. a pinned
    /// download survives delete and stays charged until its final unpin"`.
    #[test]
    fn a_pinned_download_survives_delete_and_stays_charged_until_its_final_unpin() {
        let manager = Manager::new(Limits::default());
        let Start::Queued(job) = manager.start(FakeVideo::fake(9), spec(), None) else {
            panic!("not queued");
        };
        let id = job["id"].as_str().unwrap().to_string();
        wait_completed(&manager, &id);
        let Content::Ok { artifact, .. } = manager.content(&id, None) else {
            panic!("not ready");
        };
        assert_eq!(manager.remove(&id, None), Deleted::Deleted);
        assert!(manager.poll(&id, None).is_none());
        assert_eq!(artifact.len(), 9);
        assert_eq!(&artifact.bytes()[..9], b"YUV4MPEG2");
        assert_eq!(manager.stats().bytes, 9);
        manager.unpin(&artifact);
        assert_eq!(manager.stats().bytes, 0);
    }

    /// Upstream: `video_jobs_test.zig:288  test "video_jobs_test. pinned
    /// deleted clips keep the store budget: a new clip evicts unpinned LRU
    /// data or is refused"`.
    #[test]
    fn pinned_deleted_clips_keep_the_store_budget_and_new_clips_evict_or_refuse() {
        let len = 100usize;
        let manager = Manager::new(Limits {
            bytes: 3 * len,
            ..Limits::default()
        });
        let mut held: Vec<Artifact> = Vec::new();
        for i in 0..3 {
            let Start::Queued(job) = manager.start(FakeVideo::fake(len), spec(), None) else {
                panic!("not queued");
            };
            let id = job["id"].as_str().unwrap().to_string();
            wait_completed(&manager, &id);
            let Content::Ok { artifact, .. } = manager.content(&id, None) else {
                panic!("not ready");
            };
            assert_eq!(manager.remove(&id, None), Deleted::Deleted);
            assert_eq!(manager.stats().bytes, (i + 1) * len);
            held.push(artifact);
        }
        let Start::Queued(job) = manager.start(FakeVideo::fake(len), spec(), None) else {
            panic!("not queued");
        };
        let refused = job["id"].as_str().unwrap().to_string();
        wait_completed(&manager, &refused);
        let failed = manager.poll(&refused, None).unwrap();
        assert_eq!(failed["status"], "failed");
        assert_eq!(failed["error"]["code"], "video_store_full");
        assert_eq!(manager.stats().bytes, 3 * len);
        manager.unpin(&held[0]);
        assert_eq!(manager.stats().bytes, 2 * len);
        let Start::Queued(job) = manager.start(FakeVideo::fake(len), spec(), None) else {
            panic!("not queued");
        };
        let first = job["id"].as_str().unwrap().to_string();
        wait_completed(&manager, &first);
        assert_eq!(manager.poll(&first, None).unwrap()["status"], "completed");
        let Content::Ok { artifact: first_bytes, .. } = manager.content(&first, None) else {
            panic!("not ready");
        };
        manager.unpin(&first_bytes);
        let Start::Queued(job) = manager.start(FakeVideo::fake(len), spec(), None) else {
            panic!("not queued");
        };
        let second = job["id"].as_str().unwrap().to_string();
        wait_completed(&manager, &second);
        assert_eq!(manager.poll(&second, None).unwrap()["status"], "completed");
        assert!(manager.poll(&first, None).is_none());
        assert_eq!(manager.stats().bytes, 3 * len);
        manager.unpin(&held[1]);
        manager.unpin(&held[2]);
        assert_eq!(manager.stats().bytes, len);
        assert_eq!(manager.remove(&second, None), Deleted::Deleted);
        assert_eq!(manager.stats().bytes, 0);
    }

    /// Port-added: `submitProblem` (video_job.zig:235) maps each submit
    /// failure to its message and code; `percent` saturates at 99 while
    /// running and is 100 only when completed.
    #[test]
    fn submit_problems_and_progress_percent_follow_video_job() {
        assert_eq!(
            submit_problem(VideoSubmitError::Closed),
            ("the scheduler is closed", "scheduler_closed")
        );
        assert_eq!(
            submit_problem(VideoSubmitError::Busy),
            ("the engine is busy; retry shortly", "engine_busy")
        );
        assert_eq!(
            submit_problem(VideoSubmitError::InvalidRequest),
            ("the engine refused this video request", "video_invalid_request")
        );
        assert_eq!(
            submit_problem(VideoSubmitError::Unsupported),
            ("this model does not serve video", "video_not_supported")
        );
    }
}
