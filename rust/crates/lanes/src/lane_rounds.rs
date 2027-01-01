//! A family's round planner under the lane host: prompts in pieces between the
//! other streams' decode rounds.
//!
//! Port of `zig/src/core/lane_rounds.zig` (354 lines): the planner's public
//! shapes (`Rounds`, `Verdict`, `Piece`, `Ask`, `Proposers`), the `seconds`
//! conversion, the admission/wait/refusal pass, and the full ported round:
//! opened admitted streams (`lane_stream::open`), `begin_stream`, prompt pieces
//! (batched when `piece_runs`), `run_finals` (`prepare_finals`, `finish_streams`
//! join-drafts and `finish_stream`), the decode round, token delivery, `left`
//! and `after` notifications, `drop_piece`, plus the engine-thread `run`/`loop`
//! under the family planner. Folded-memory ops remain compile-out gaps (the
//! Rust host has no folded-memory controller path); the host's idling uses the
//! safe mutex/condvar state instead of upstream's seqlock and raw pointers.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use tensorfold_core::wait_reason::Wait;
use tensorfold_engine::Reason;

use crate::lane_host::{Job, LaneHost, Shared};

/// Upstream `engine_api.zig:279  pub const stale_message`: queued replies ended
/// while the device lacks a put-back.
const STALE_MESSAGE: &str = "a Living Weights delete could not be put back on the device: send the delete again to retry it, or restart the server";

/// A family's round planner: admissions, then `admitted`, begins, prompt
/// pieces, a decode round, finals, `after`.
///
/// Upstream: `lane_rounds.zig:18  pub const Rounds`.
pub struct Rounds<'a> {
    pub planner: &'a mut dyn Planner,
}

/// The planner callbacks upstream keeps in `Rounds.VTable` (safe trait form).
///
/// Upstream: `lane_rounds.zig:38  pub const VTable`.
pub trait Planner {
    /// An admission pass starts (a lane is free and requests wait).
    fn begin_admit(&mut self);
    /// The next queued request: start it, wait (it and those behind) or skip it,
    /// each naming why, or refuse it.
    fn admit(&mut self, ask: Ask) -> (Verdict, String);
    /// The pass is decided: what runs before the admitted streams begin.
    fn admitted(&mut self) -> Result<(), String>;
    /// Around an admitted request's stream begin (`damaged`: its saved prefix
    /// could not be restored).
    fn arm(&mut self, key: usize);
    fn began(&mut self, key: usize, damaged: bool);
    /// This round's pieces, in order, and the requests whose prompts are in.
    fn plan(&mut self, pieces: &mut Vec<Piece>, finals: &mut Vec<usize>) -> Result<(), String>;
    /// A request left: finished, cancelled, failed or refused, started or not.
    fn left(&mut self, key: usize);
    /// After the round: the pieces' seconds and the decode round's (finals
    /// included).
    fn after(&mut self, piece_s: f64, decode_s: f64);
}

/// Why a request stays queued / the planner's verdict.
///
/// Upstream: `lane_rounds.zig:34  pub const Verdict`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Admit,
    Wait(Wait),
    Skip(Wait),
    Refuse,
}

/// Upstream: `lane_rounds.zig:35  pub const Piece`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub key: usize,
    pub start: u64,
    pub end: u64,
    pub save: bool,
    pub run: bool,
}

impl Piece {
    pub fn new(key: usize, start: u64, end: u64, save: bool) -> Piece {
        Piece {
            key,
            start,
            end,
            save,
            run: true,
        }
    }
}

/// Upstream: `lane_rounds.zig:36  pub const Ask`.
#[derive(Clone, Copy, Debug)]
pub struct Ask<'a> {
    pub key: usize,
    pub prompt: &'a [u32],
    pub max_tokens: u32,
    pub submitted_s: f64,
}

/// A family's copy-proposer factory (upstream `Proposers`; Rust builders own
/// their proposer directly, so this shape is kept for callers that need it).
///
/// Upstream: `lane_rounds.zig:58  pub const Proposers`.
pub trait Proposers {
    fn make(&mut self, prompt: &[u32], eos: &[u32]) -> Result<Box<dyn crate::proposer::Proposer>, String>;
}

/// One round's seconds from nanoseconds.
///
/// Upstream: `lane_rounds.zig:352  fn seconds`.
pub fn seconds(ns: i128) -> f64 {
    ns as f64 / 1e9
}

/// How one admission pass asks the planner (`Rounds.VTable`'s begin_admit and
/// admit, over an external planner or the host-stored one).
trait Admission {
    fn begin_admit(&mut self);
    fn admit(&mut self, ask: Ask<'static>) -> (Verdict, String);
}

struct ExternalPlanner<'a>(&'a mut dyn Planner);

impl Admission for ExternalPlanner<'_> {
    fn begin_admit(&mut self) {
        self.0.begin_admit();
    }
    fn admit(&mut self, ask: Ask<'static>) -> (Verdict, String) {
        self.0.admit(ask)
    }
}

struct HostPlanner<'a>(&'a LaneHost);

impl Admission for HostPlanner<'_> {
    fn begin_admit(&mut self) {
        planner_call(self.0, (), |p| p.begin_admit());
    }
    fn admit(&mut self, ask: Ask<'static>) -> (Verdict, String) {
        planner_call(
            self.0,
            (Verdict::Wait(Wait::EngineBusy), String::new()),
            |p| p.admit(ask),
        )
    }
}

/// The admission decision of one pass before any admitted/failed action runs:
/// the jobs admitted this pass, and the refused ones with the planner's words.
struct Decided {
    admits: Vec<Arc<Mutex<Job>>>,
    refused: Vec<(Arc<Mutex<Job>>, String, usize)>,
}

/// The admission half of upstream `round` under the host lock: `begin_admit`,
/// walking queued requests while lanes are free and no pressure holds, storing
/// each skip/wait reason (and the shared `behind` reason for a wait and those
/// behind it, or `engine_busy`/`memory_pressure`), moving admitted jobs to the
/// admitted list with `note_admission`, and taking refused jobs out to finish.
///
/// Upstream: `lane_rounds.zig:74-116  fn round` (the admission pass).
fn decide_admission(h: &Arc<LaneHost>, planner: &mut dyn Admission) -> Decided {
    let mut out = Decided {
        admits: Vec::new(),
        refused: Vec::new(),
    };
    let mut shared = h.lock();
    let stale = h.stale.load(Ordering::Acquire);
    let holds = crate::lane_host_pressure::holds_level(h.pressure_level(), shared.admitted.len());
    let disk_holding = shared.disk.holding();
    if !stale
        && !shared.queued.is_empty()
        && shared.admitted.len() < h.info.lanes as usize
        && !holds
        && !disk_holding
    {
        planner.begin_admit();
        let mut free = h.info.lanes as usize - shared.admitted.len();
        let mut i: usize = 0;
        let mut rest: Option<Wait> = None; // why the jobs from `i` on wait, when the planner said
        while i < shared.queued.len() && free > 0 {
            let pressure = crate::lane_host_pressure::holds_level(
                h.pressure_level(),
                shared.admitted.len(),
            );
            if pressure {
                break;
            }
            let job = Arc::clone(&shared.queued[i]);
            let key = Arc::as_ptr(&job) as usize;
            let (prompt, max_tokens, submitted) = {
                let j = job.lock().unwrap_or_else(|e| e.into_inner());
                (j.request.prompt, j.request.max_tokens, j.submitted)
            };
            let ask = Ask {
                key,
                prompt,
                max_tokens,
                submitted_s: seconds(submitted),
            };
            let (verdict, why) = planner.admit(ask);
            match verdict {
                Verdict::Admit => {
                    shared.queued.remove(i);
                    {
                        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
                        j.note_admission(crate::rows_io::now_ns());
                    }
                    shared.admitted.push(Arc::clone(&job));
                    out.admits.push(job);
                    free -= 1;
                }
                Verdict::Skip(wait) => {
                    job.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = wait;
                    i += 1;
                }
                Verdict::Wait(wait) => {
                    rest = Some(wait);
                    break;
                }
                Verdict::Refuse => {
                    shared.queued.remove(i);
                    out.refused.push((job, why, key));
                }
            }
        }
        // those behind a wait wait with it (FIFO); else the pass ran out of lanes, or pressure came
        let pressure = crate::lane_host_pressure::holds_level(
            h.pressure_level(),
            shared.admitted.len(),
        );
        let behind = rest.unwrap_or(if pressure {
            Wait::MemoryPressure
        } else {
            Wait::EngineBusy
        });
        for job in shared
            .queued
            .iter()
            .skip(i.min(shared.queued.len()))
        {
            job.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = behind;
        }
    } else {
        let why = if stale {
            Wait::EngineUnavailable
        } else if crate::lane_host_pressure::holds_level(
            h.pressure_level(),
            shared.admitted.len(),
        ) {
            Wait::MemoryPressure
        } else {
            Wait::EngineBusy
        };
        for job in &shared.queued {
            job.lock().unwrap_or_else(|e| e.into_inner()).wait_reason = why;
        }
    }
    out
}

/// The admission half of upstream `round` with an external planner (the Rig
/// seam): returns the jobs admitted this pass and finishes refused ones with
/// the planner's words as `planner_refused`.
pub fn admit_pass(h: &Arc<LaneHost>, planner: &mut dyn Planner) -> Vec<Arc<Mutex<Job>>> {
    let decided = decide_admission(h, &mut ExternalPlanner(planner));
    for (job, why, key) in decided.refused {
        // its reply: a failure, no code
        crate::lane_host_load::failed(h, crate::lane_host_load::Failure::PlannerRefused);
        planner.left(key);
        crate::lane_host_end::finish_job(h, &job, Reason::Failed, &why, false);
    }
    crate::lane_host_load::publish(h);
    decided.admits
}

/// A planner callback with the host's planner held only for the call, so a
/// finish inside the round (`left`) never deadlocks on the planner lock.
fn planner_call<R>(
    h: &LaneHost,
    default: R,
    f: impl FnOnce(&mut dyn Planner) -> R,
) -> R {
    let mut guard = h.rounds.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_mut() {
        Some(p) => f(&mut **p),
        None => default,
    }
}

/// The job an admitted key names (Arc pointer identity), if it is still
/// admitted.
fn job_by_key(h: &Arc<LaneHost>, key: usize) -> Option<Arc<Mutex<Job>>> {
    h.lock()
        .admitted
        .iter()
        .find(|j| Arc::as_ptr(j) as usize == key)
        .cloned()
}

/// The job's stream pointer (the box is stable while the job holds it).
fn stream_ptr(job: &Arc<Mutex<Job>>) -> Option<*mut crate::stream::Stream<'static>> {
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    j.stream
        .as_mut()
        .map(|s| &mut **s as *mut crate::stream::Stream<'static>)
}

fn stream_finished(job: &Arc<Mutex<Job>>) -> bool {
    let j = job.lock().unwrap_or_else(|e| e.into_inner());
    j.stream.as_ref().is_none_or(|s| s.finished)
}

/// One round under the family's planner; false when it did nothing (nothing to
/// admit, prefill or decode).
///
/// Upstream: `lane_rounds.zig:65  fn round`.
pub fn round(h: &Arc<LaneHost>) -> bool {
    let mut did = false;
    // the admission pass, decided whole before any of it runs
    let Decided { admits, refused } = decide_admission(h, &mut HostPlanner(h));
    for (job, why, _key) in refused {
        // its reply: a failure, no code
        crate::lane_host_load::failed(h, crate::lane_host_load::Failure::PlannerRefused);
        crate::lane_host_end::finish_job(h, &job, Reason::Failed, &why, false);
    }
    crate::lane_host_load::publish(h);
    if let Err(e) = planner_call(h, Ok(()), |p| p.admitted()) {
        crate::lane_host_end::failed(h, &e);
        crate::lane_host_end::fail_all(h, &e);
        return true;
    }
    for job in &admits {
        did = true;
        if !crate::lane_stream::open(h, job) {
            continue;
        }
        let key = Arc::as_ptr(job) as usize;
        planner_call(h, (), |p| p.arm(key));
        let Some(ptr) = stream_ptr(job) else {
            continue;
        };
        let begun = {
            let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
            crate::pieces::begin_stream(&mut core, ptr)
        };
        match begun {
            Err(e) => {
                crate::lane_host_end::drop_failed_error(h, job, &e);
            }
            Ok(b) => {
                if b.damaged {
                    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
                    crate::lane_host_load::fell_back(h, &mut j);
                }
                planner_call(h, (), |p| p.began(key, b.damaged));
            }
        }
    }
    // this round's pieces, a decode round of the streams decoding, then the prompts whose rows are in
    let planned = {
        let mut pieces = Vec::new();
        let mut finals = Vec::new();
        let r = planner_call(h, Ok(()), |p| p.plan(&mut pieces, &mut finals));
        match r {
            Ok(()) => {
                *h.pieces.lock().unwrap_or_else(|e| e.into_inner()) = pieces;
                *h.finals.lock().unwrap_or_else(|e| e.into_inner()) = finals;
                Ok(())
            }
            Err(e) => Err(e),
        }
    };
    if let Err(e) = planned {
        crate::lane_host_end::failed(h, &e);
        crate::lane_host_end::fail_all(h, &e);
        return true;
    }
    let t0 = crate::rows_io::now_ns();
    let piece_runs = {
        let core = h.core.lock().unwrap_or_else(|e| e.into_inner());
        core.cfg.piece_runs && core.backend.has_pieces_run()
    };
    if piece_runs {
        // bounded calls for the round's pieces; a failed batch drops each affected job once
        let mut at: usize = 0;
        loop {
            let total = h.pieces.lock().unwrap_or_else(|e| e.into_inner()).len();
            if at >= total {
                break;
            }
            let mut list: Vec<crate::backend::Piece<'static>> = Vec::new();
            let mut jobs: Vec<Arc<Mutex<Job>>> = Vec::new();
            while at < total && list.len() < 16 {
                let piece = h.pieces.lock().unwrap_or_else(|e| e.into_inner())[at];
                at += 1;
                if !piece.run {
                    continue;
                }
                did = true;
                let Some(job) = job_by_key(h, piece.key) else {
                    continue;
                };
                if stream_finished(&job) {
                    continue;
                }
                let Some(ptr) = stream_ptr(&job) else {
                    continue;
                };
                list.push(crate::backend::Piece {
                    stream: ptr,
                    start: piece.start,
                    end: piece.end,
                    save: piece.save,
                });
                jobs.push(job);
            }
            if !list.is_empty() {
                let r = {
                    let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
                    crate::pieces::pieces(&mut core, &list)
                };
                match r {
                    Err(e) => {
                        let msg = e.to_string();
                        crate::lane_host_end::failed(h, &msg);
                        for (i, job) in jobs.iter().enumerate() {
                            if jobs[..i].iter().any(|previous| Arc::ptr_eq(previous, job)) {
                                continue;
                            }
                            drop_piece_host(h, job, &msg);
                        }
                    }
                    Ok(()) => {
                        // #2349: a scoped restore may fail in the first piece; no
                        // fresh prefill row stands in for it (`lane_host_fill.zig:229`).
                        for (i, job) in jobs.iter().enumerate() {
                            if jobs[..i].iter().any(|previous| Arc::ptr_eq(previous, job)) {
                                continue;
                            }
                            crate::lane_host::refuse_handover_job(h, job);
                        }
                    }
                }
            }
        }
    } else {
        let mut at: usize = 0;
        loop {
            let total = h.pieces.lock().unwrap_or_else(|e| e.into_inner()).len();
            if at >= total {
                break;
            }
            let piece = h.pieces.lock().unwrap_or_else(|e| e.into_inner())[at];
            at += 1;
            if !piece.run {
                continue;
            }
            did = true;
            let Some(job) = job_by_key(h, piece.key) else {
                continue;
            };
            if stream_finished(&job) {
                continue;
            }
            let Some(ptr) = stream_ptr(&job) else {
                continue;
            };
            let r = {
                let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
                crate::pieces::piece(&mut core, ptr, piece.start, piece.end, piece.save)
            };
            match r {
                Err(e) => {
                    let msg = e.to_string();
                    crate::lane_host_end::failed(h, &msg);
                    drop_piece_host(h, &job, &msg);
                }
                Ok(()) => {
                    // #2349: a scoped restore failing in a piece fails the job
                    // before any fresh prefill goes out.
                    crate::lane_host::refuse_handover_job(h, &job);
                }
            }
        }
    }
    let t1 = crate::rows_io::now_ns();
    // Config.join_tail: a joined prompt's last token decodes in this round's window; else its own runs after
    let join_tail = h
        .core
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .cfg
        .join_tail;
    let has_finals = || !h.finals.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
    if join_tail && has_finals() {
        did = true;
        run_finals(h);
    }
    let active = h
        .core
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .active_count();
    if active > 0 {
        did = true;
        let trace = h.trace_handle();
        let mut traced = trace.as_ref().map(|t| {
            let live = h
                .core
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .live
                .len();
            crate::lane_trace::Event::round(t, live)
        });
        let stepped = {
            let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
            core.step()
        };
        if let Err(e) = stepped {
            if let (Some(t), Some(e)) = (&trace, traced.as_mut()) {
                t.end_failed(e);
            }
            crate::lane_host_end::fail_round(h, &e.to_string());
            return true;
        }
        if let (Some(t), Some(e)) = (&trace, traced.as_mut()) {
            t.end(e);
        }
    }
    if !join_tail && has_finals() {
        did = true;
        run_finals(h);
    }
    let t2 = crate::rows_io::now_ns();
    let mut i: usize = 0;
    loop {
        let Some(job) = h.lock().admitted.get(i).cloned() else {
            break;
        };
        let started = job.lock().unwrap_or_else(|e| e.into_inner()).started;
        if started && crate::lane_host::deliver(h, &job) {
            // it left the list: the next job slid into slot i
            h.lock().admitted.retain(|j| !Arc::ptr_eq(j, &job));
            continue;
        }
        i += 1;
    }
    planner_call(h, (), |p| p.after(seconds(t1 - t0), seconds(t2 - t1)));
    crate::lane_host_load::publish(h);
    did
}

/// A job whose piece failed: dropped and taken out of this round's finals
/// (`drop` frees the job).
///
/// Upstream: `lane_rounds.zig:212  fn dropPiece`.
fn drop_piece_host(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>, message: &str) {
    let key = Arc::as_ptr(job) as usize;
    for piece in h
        .pieces
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter_mut()
    {
        if piece.key == key {
            piece.run = false;
        }
    }
    h.finals
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&x| x != key);
    crate::lane_host_load::failed(h, crate::lane_host_load::Failure::BackendPrompt);
    crate::lane_host_end::drop_failed(h, job, message);
}

/// A job whose piece failed: dropped and taken out of this round's finals.
/// The caller drops the job itself (a test helper for the bookkeeping half).
///
/// Upstream: `lane_rounds.zig:212  fn dropPiece`.
pub fn drop_piece_lists(pieces: &mut [Piece], finals: &mut Vec<usize>, key: usize) {
    for piece in pieces.iter_mut() {
        if piece.key == key {
            piece.run = false;
        }
    }
    finals.retain(|&x| x != key);
}


/// The prompts whose rows are in: each stream's last row (Engine.finishStream),
/// then it decodes with the rounds.
///
/// Upstream: `lane_rounds.zig:226  fn runFinals`.
fn run_finals(h: &Arc<LaneHost>) {
    let (replay_runs, join_tail, join_drafts) = {
        let core = h.core.lock().unwrap_or_else(|e| e.into_inner());
        (
            core.cfg.replay_runs,
            core.cfg.join_tail,
            core.cfg.join_drafts,
        )
    };
    if replay_runs {
        // Prepare every final before finishing any, with no singleton tail skipped by prepareFinals.
        let finals = h.finals.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut remaining: usize = 0;
        for &key in &finals {
            if let Some(job) = job_by_key(h, key)
                && !stream_finished(&job)
            {
                remaining += 1;
            }
        }
        let mut at: usize = 0;
        while remaining > 0 {
            let cap: usize = if remaining == 17 { 15 } else { 16 };
            let mut ss: Vec<*mut crate::stream::Stream<'static>> = Vec::new();
            while at < finals.len() && ss.len() < cap {
                let Some(job) = job_by_key(h, finals[at]) else {
                    at += 1;
                    continue;
                };
                at += 1;
                if stream_finished(&job) {
                    continue;
                }
                let Some(ptr) = stream_ptr(&job) else {
                    continue;
                };
                ss.push(ptr);
            }
            if ss.is_empty() {
                break;
            }
            let n = ss.len();
            let prepared = {
                let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
                crate::pieces::prepare_finals(&mut core, &ss)
            };
            if let Err(e) = prepared {
                let msg = e.to_string();
                crate::lane_host_end::failed(h, &msg);
                crate::lane_host_end::fail_all(h, &msg);
                return;
            }
            remaining -= n;
        }
    }
    if join_tail && join_drafts {
        // the round's finals together: the joined prompts' first drafts in one pass (Engine.finishStreams)
        let finals = h.finals.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut at: usize = 0;
        while at < finals.len() {
            let mut ss: Vec<*mut crate::stream::Stream<'static>> = Vec::new();
            let mut jobs: Vec<Arc<Mutex<Job>>> = Vec::new();
            while at < finals.len() && ss.len() < 16 {
                let key = finals[at];
                at += 1;
                let Some(job) = job_by_key(h, key) else {
                    continue;
                };
                if stream_finished(&job) {
                    continue;
                }
                let Some(ptr) = stream_ptr(&job) else {
                    continue;
                };
                ss.push(ptr);
                jobs.push(job);
            }
            if ss.is_empty() {
                continue;
            }
            let n = ss.len();
            let mut errs: Vec<Option<crate::Error>> = vec![None; n];
            let joined = {
                let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
                match crate::pieces::finish_streams(&mut core, &ss, &mut errs) {
                    Ok(joined) => joined,
                    Err(e) => {
                        for x in &mut errs {
                            *x = Some(e.clone());
                        }
                        0
                    }
                }
            };
            // a round's line when its finished prompts' first drafts joined in one pass
            if joined > 0 {
                eprintln!(
                    "join drafts: {joined} of {n} finished prompts drafted in one pass"
                );
            }
            for (job, x) in jobs.iter().zip(errs) {
                if let Some(e) = x {
                    if matches!(e, crate::Error::Cancelled) {
                        crate::lane_host_end::cancel(h, job);
                    } else {
                        crate::lane_host_end::drop_failed_error(h, job, &e);
                    }
                    continue;
                }
                // #2349: a scoped restore that failed in this final fails the
                // job before any fresh prefill stands in.
                if crate::lane_host::refuse_handover_job(h, job) {
                    continue;
                }
                let began = job.lock().unwrap_or_else(|e| e.into_inner()).began;
                if let Some(ptr) = stream_ptr(job) {
                    crate::lane_host::prefilled(h, job, began, ptr);
                }
            }
        }
        return;
    }
    let finals = h.finals.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for key in finals {
        let Some(job) = job_by_key(h, key) else {
            continue;
        };
        if stream_finished(&job) {
            continue;
        }
        let Some(ptr) = stream_ptr(&job) else {
            continue;
        };
        let finished = {
            let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
            crate::pieces::finish_stream(&mut core, ptr)
        };
        match finished {
            Ok(()) => {
                if crate::lane_host::refuse_handover_job(h, &job) {
                    continue;
                }
                let began = job.lock().unwrap_or_else(|e| e.into_inner()).began;
                crate::lane_host::prefilled(h, &job, began, ptr);
            }
            Err(e) => {
                if matches!(e, crate::Error::Cancelled) {
                    crate::lane_host_end::cancel(h, &job);
                } else {
                    crate::lane_host_end::drop_failed_error(h, &job, &e);
                }
            }
        }
    }
}

/// Queued replies ended with `STALE_MESSAGE` while the device lacks a put-back.
///
/// Upstream: `lane_host_learn.zig:21  pub fn refuse`.
pub(crate) fn learn_refuse(h: &Arc<LaneHost>) {
    loop {
        let job = {
            let mut shared = h.lock();
            if !h.stale.load(Ordering::Acquire) || shared.queued.is_empty() {
                break;
            }
            shared.queued.remove(0)
        };
        crate::lane_host_end::finish_job(h, &job, Reason::Failed, STALE_MESSAGE, false);
    }
}

/// Learning runs only when nothing else waits: no stream, queued request or
/// cancel (called under the lock).
///
/// Upstream: `lane_host_learn.zig:32  pub fn ready`.
fn learn_ready_locked(h: &LaneHost, shared: &Shared) -> bool {
    let work = h.lesson_open.load(Ordering::Acquire)
        || !h
            .lessons
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty();
    let has_learner = h
        .learner
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some();
    has_learner
        && work
        && shared.queued.is_empty()
        && shared.admitted.is_empty()
        && shared.cancels.is_empty()
}

/// The engine thread under a round planner; an idle round waits for an arrival,
/// a cancel or a short timeout.
///
/// Upstream: `lane_rounds.zig:296  pub fn run`.
pub fn run(h: &Arc<LaneHost>) {
    loop {
        crate::lane_host_backlog::step(h); // holds precede activity: waits are idle
        let mut activity = h.activity.as_ref().map(|a| a.enter());
        crate::lane_host_end::take_cancels(h);
        crate::lane_host_load::publish(h);
        crate::lane_host_pressure::step(h);
        crate::lane_host_rows::answer(h);
        crate::lane_host_score::answer(h);
        learn_refuse(h);
        crate::lane_host_memory::answer_one_in_flight(h);
        let mut shared = h.lock();
        if h.closing.load(Ordering::Acquire) {
            let left = shared.queued.len() + shared.admitted.len();
            drop(shared);
            if h.lesson_open.load(Ordering::Acquire) {
                if let Some(learner) = h
                    .learner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_mut()
                {
                    learner.abort();
                }
                h.lesson_open.store(false, Ordering::Release);
            }
            if left == 0 {
                crate::lane_host::flush_rows(h);
                return;
            }
            crate::lane_host_end::close_all(h);
            crate::lane_host_load::publish(h);
            continue;
        }
        let work = !shared.admitted.is_empty()
            || (!shared.queued.is_empty() && shared.admitted.len() < h.info.lanes as usize);
        if !work && crate::lane_host_memory::ready_locked(h, &shared) {
            drop(shared);
            crate::lane_host_memory::answer(h);
            continue;
        }
        if !work && learn_ready_locked(h, &shared) {
            drop(shared);
            crate::lane_host::learn_step(h);
            continue;
        }
        if !work {
            if let Some(mut scope) = activity.take() {
                scope.end();
            }
            let busy = h.busy_state(&shared);
            crate::lane_activity::idle(h.weight_release.as_ref(), shared.closing, &busy);
            let idle_action = crate::lane_host_rows::idle_action(h, &mut shared);
            if let Some(action) = idle_action {
                drop(shared);
                crate::lane_host_rows::run_idle_action(h, action);
                continue;
            }
            if shared.cancels.is_empty()
                && (!h.memory_loop() || crate::lane_host_memory::pending(h) == 0)
            {
                let _ = h
                    .wake_condvar()
                    .wait_timeout(shared, std::time::Duration::from_millis(100));
            }
            continue;
        }
        drop(shared);
        let did = round(h);
        crate::lane_host::note_live(h);
        crate::lane_host_load::publish(h);
        if !did {
            let shared = h.lock();
            if shared.cancels.is_empty() {
                let _ = h
                    .wake_condvar()
                    .wait_timeout(shared, std::time::Duration::from_millis(20));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `lane_rounds.zig:352` `seconds` converts nanoseconds.
    #[test]
    fn seconds_converts_nanoseconds() {
        assert_eq!(seconds(1_000_000_000), 1.0);
        assert_eq!(seconds(500_000_000), 0.5);
        assert_eq!(seconds(0), 0.0);
    }

    /// Upstream: `lane_rounds.zig:212` `dropPiece`: a failed job's pieces stop
    /// running and leave the round's finals; other jobs keep theirs.
    #[test]
    fn drop_piece_stops_its_pieces_and_removes_its_finals() {
        let mut pieces = [
            Piece::new(1, 0, 3, false),
            Piece::new(2, 0, 3, false),
            Piece::new(1, 3, 6, false),
        ];
        let mut finals = vec![1, 2];
        drop_piece_lists(&mut pieces, &mut finals, 1);
        assert!(!pieces[0].run && !pieces[2].run);
        assert!(pieces[1].run);
        assert_eq!(finals, vec![2]);
    }

    #[test]
    fn verdicts_carry_the_planners_wait_reason() {
        assert_eq!(Verdict::Admit, Verdict::Admit);
        assert_eq!(Verdict::Wait(Wait::EngineBusy), Verdict::Wait(Wait::EngineBusy));
        assert_eq!(Verdict::Skip(Wait::PrefixCut), Verdict::Skip(Wait::PrefixCut));
        assert_eq!(Verdict::Refuse, Verdict::Refuse);
    }

    /// Port-added: `admit_pass` moves an admitted head, names a skip, and
    /// gives a wait and the jobs behind it the planner's wait reason.
    #[test]
    fn admit_pass_moves_the_admitted_head_and_names_the_waits_behind_it() {
        use crate::lane_host::LaneHost;
        use tensorfold_engine::{Engine as _, Event, EventSink, Id, Request};

        struct Sink;
        impl EventSink for Sink {
            fn event(&mut self, _id: Id, _e: Event<'_>) {}
        }

        struct P {
            began: bool,
        }
        impl Planner for P {
            fn begin_admit(&mut self) {
                self.began = true;
            }
            fn admit(&mut self, ask: Ask) -> (Verdict, String) {
                match ask.prompt[0] {
                    5 => (Verdict::Admit, String::new()),
                    1 => (Verdict::Skip(Wait::PrefillConcurrent), String::new()),
                    2 => (Verdict::Wait(Wait::KvPool), String::new()),
                    _ => (Verdict::Refuse, "refused".to_owned()),
                }
            }
            fn admitted(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn arm(&mut self, _key: usize) {}
            fn began(&mut self, _key: usize, _damaged: bool) {}
            fn plan(&mut self, _pieces: &mut Vec<Piece>, _finals: &mut Vec<usize>) -> Result<(), String> {
                Ok(())
            }
            fn left(&mut self, _key: usize) {}
            fn after(&mut self, _piece_s: f64, _decode_s: f64) {}
        }

        const ADMIT: [u32; 2] = [5, 7];
        const SKIP: [u32; 2] = [1, 7];
        const WAIT: [u32; 2] = [2, 7];
        const BEHIND: [u32; 2] = [4, 7];
        let host = Arc::new(LaneHost::test_host(2));
        for (i, prompt) in [&ADMIT, &SKIP, &WAIT, &BEHIND].into_iter().enumerate() {
            host.submit(
                i as u64 + 1,
                Box::new(Request {
                    prompt,
                    max_tokens: 4,
                    ..Request::default()
                }),
                Box::new(Sink),
            )
            .unwrap();
        }
        let mut planner = P { began: false };
        let admitted = admit_pass(&host, &mut planner);
        assert!(planner.began);
        assert_eq!(1, admitted.len());
        assert_eq!(5, admitted[0].lock().unwrap().request.prompt[0]);
        let status = host.status(&mut []);
        assert_eq!(1, status.running);
        assert_eq!(3, status.waiting);
        crate::lane_host_end::close_all(&host);
    }

    // ---- upstream `lane_rounds_test.zig` host walks (full round / engine thread) ----

    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};
    use tensorfold_engine::{
        Engine as _, Event as ApiEvent, EventSink as ApiSink, Id as ApiId,
        Info as ApiInfo, LearnEvent, LearnReport, LearnRequest, LearnSink, Learner,
        LearnerStep, OwnedLesson, Reason as ApiReason, Request as ApiRequest,
    };
    use crate::backend::FixedClock;
    use crate::config::{Config as LanesConfig, Cost as LanesCost, Model as LanesModel};
    use crate::fake::Fake as LanesFake;
    use crate::lane_host::LaneHost as Host;

    #[derive(Clone, Default)]
    struct ReplyBox {
        inner: Arc<Mutex<ReplyInner>>,
    }

    #[derive(Default)]
    struct ReplyInner {
        tokens: Vec<u32>,
        done: Option<ApiReason>,
    }

    impl ReplyBox {
        fn new() -> ReplyBox {
            ReplyBox::default()
        }
        fn wait(&self) -> ApiReason {
            let until = Instant::now() + Duration::from_secs(30);
            loop {
                if let Some(r) = self.inner.lock().unwrap().done {
                    return r;
                }
                assert!(Instant::now() < until, "ReplyNeverFinished");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        fn tokens(&self) -> Vec<u32> {
            self.inner.lock().unwrap().tokens.clone()
        }
    }

    impl ApiSink for ReplyBox {
        fn event(&mut self, _id: ApiId, e: ApiEvent<'_>) {
            let mut g = self.inner.lock().unwrap();
            match e {
                ApiEvent::Tokens(t) => g.tokens.extend_from_slice(t),
                ApiEvent::Finished(f) => g.done = Some(f.reason),
                _ => {}
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Seq {
        key: usize,
        n: u64,
        done: u64,
        decoding: bool,
    }

    #[derive(Default)]
    struct PlanState {
        seqs: Vec<Seq>,
        waits: u32,
        rounds: u32,
        mixed: u32,
    }

    /// A family planner that admits one prompt at a time, runs `rows` rows a
    /// piece and lists a final once its rows are in (the upstream tests' Plan).
    struct SeqPlanner {
        state: Arc<Mutex<PlanState>>,
        rows: u64,
        one_prompt: bool,
    }

    impl SeqPlanner {
        fn new(rows: u64, one_prompt: bool) -> (SeqPlanner, Arc<Mutex<PlanState>>) {
            let state = Arc::new(Mutex::new(PlanState::default()));
            (
                SeqPlanner {
                    state: Arc::clone(&state),
                    rows,
                    one_prompt,
                },
                state,
            )
        }
    }

    impl Planner for SeqPlanner {
        fn begin_admit(&mut self) {}
        fn admit(&mut self, ask: Ask) -> (Verdict, String) {
            let mut p = self.state.lock().unwrap();
            if self.one_prompt && p.seqs.iter().any(|x| !x.decoding) {
                p.waits += 1;
                return (Verdict::Wait(Wait::EngineBusy), String::new());
            }
            p.seqs.push(Seq {
                key: ask.key,
                n: ask.prompt.len() as u64,
                done: 0,
                decoding: false,
            });
            (Verdict::Admit, String::new())
        }
        fn admitted(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn arm(&mut self, _key: usize) {}
        fn began(&mut self, _key: usize, _damaged: bool) {}
        fn plan(&mut self, pieces: &mut Vec<Piece>, finals: &mut Vec<usize>) -> Result<(), String> {
            let mut p = self.state.lock().unwrap();
            pieces.clear();
            finals.clear();
            let decoding = p.seqs.iter().any(|x| x.decoding);
            for i in 0..p.seqs.len() {
                if p.seqs[i].decoding {
                    continue;
                }
                if p.seqs[i].done < p.seqs[i].n - 1 {
                    let end = (p.seqs[i].done + self.rows).min(p.seqs[i].n - 1);
                    pieces.push(Piece::new(p.seqs[i].key, p.seqs[i].done, end, false));
                    p.seqs[i].done = end;
                    if decoding {
                        p.mixed += 1;
                    }
                }
                if p.seqs[i].done == p.seqs[i].n - 1 {
                    finals.push(p.seqs[i].key);
                    p.seqs[i].decoding = true;
                }
            }
            p.rounds += 1;
            Ok(())
        }
        fn left(&mut self, key: usize) {
            let mut p = self.state.lock().unwrap();
            if let Some(i) = p.seqs.iter().position(|x| x.key == key) {
                p.seqs.remove(i);
            }
        }
        fn after(&mut self, _piece_s: f64, _decode_s: f64) {}
    }

    fn leak_config(model: LanesModel<'static>, width: u32, max_width: u32) -> &'static LanesConfig {
        Box::leak(Box::new(LanesConfig::new(&model, width, max_width).expect("the test config")))
    }

    fn piece_costs() -> &'static [LanesCost] {
        Box::leak(
            (1..=16)
                .map(|w| LanesCost {
                    width: w,
                    ms: 5.0 + 0.8 * w as f64,
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
    }

    fn leak_fake(fake: LanesFake) -> &'static mut LanesFake {
        Box::leak(Box::new(fake))
    }

    fn leak_clock() -> &'static mut FixedClock {
        Box::leak(Box::new(FixedClock::default()))
    }

    /// The fake's counters after the host stops, through the same pointer the
    /// host's leaked core borrowed (each alias read alone).
    fn read_fake<T>(ptr: *const LanesFake, f: impl FnOnce(&LanesFake) -> T) -> T {
        // Safety: the host thread is stopped and the fake is leaked for the
        // test's frame, as the test's core alias was.
        unsafe { f(&*ptr) }
    }

    fn make_host(
        cfg: &'static LanesConfig,
        fake: &'static mut LanesFake,
        clock: &'static mut FixedClock,
        lanes: u32,
        planner: Box<dyn Planner + Send>,
    ) -> Host {
        let core = crate::engine::Engine::init(cfg, fake, clock);
        Host::new(core, ApiInfo { lanes, ..ApiInfo::default() }).with_rounds(planner)
    }

    /// Mirrors `lane_rounds_test.zig:16` test "a round planner: prompts in pieces
    /// between the other streams' decode rounds, queued admissions, the same
    /// tokens".
    #[test]
    fn a_round_planner_runs_prompts_in_pieces_between_decode_rounds_with_the_same_tokens() {
        let cfg = leak_config(
            LanesModel {
                exact_width: 8,
                gpu_tokens: true,
                hidden_rows: true,
                ..LanesModel::default()
            },
            8,
            7,
        );
        let target = leak_fake(LanesFake::new());
        let clock = leak_clock();
        let (planner, state) = SeqPlanner::new(3, true);
        target.piece_backend();
        let tptr: *const LanesFake = target;
        let host = make_host(cfg, target, clock, 2, Box::new(planner));
        const P1: [u32; 10] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
        const P2: [u32; 13] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9];
        let b1 = ReplyBox::new();
        let b2 = ReplyBox::new();
        host.submit(
            1,
            Box::new(ApiRequest {
                prompt: &P1,
                max_tokens: 40,
                ..ApiRequest::default()
            }),
            Box::new(b1.clone()),
        )
        .unwrap();
        host.submit(
            2,
            Box::new(ApiRequest {
                prompt: &P2,
                max_tokens: 12,
                ..ApiRequest::default()
            }),
            Box::new(b2.clone()),
        )
        .unwrap();
        let host = host.start();
        assert_eq!(ApiReason::Length, b1.wait());
        assert_eq!(ApiReason::Length, b2.wait());
        host.stop();
        for (prompt, b) in [(&P1[..], &b1), (&P2[..], &b2)] {
            let mut history: Vec<u32> = prompt.to_vec();
            for &t in &b.tokens() {
                assert_eq!(
                    crate::fake::next(&history, None, history.len() as u64),
                    t
                );
                history.push(t);
            }
        }
        assert_eq!(40, b1.tokens().len());
        assert_eq!(12, b2.tokens().len());
        let p = state.lock().unwrap();
        assert!(p.waits > 0 && p.mixed >= 3);
        assert_eq!(3 + 4, read_fake(tptr, |f| f.pieces_run));
        assert_eq!(0, p.seqs.len());
    }

    /// Mirrors `lane_rounds_test.zig:101` test "a failed piece run fails its
    /// requests alone: their finals of the same round do not run, the host
    /// keeps serving".
    #[test]
    fn a_failed_piece_run_fails_its_requests_alone_and_the_host_keeps_serving() {
        let cfg = leak_config(
            LanesModel {
                exact_width: 16,
                gpu_tokens: true,
                mtp: true,
                speculate: true,
                speculate_early: false,
                drafts: 4,
                window_costs: piece_costs(),
                mtp_step_ms: 0.5,
                hidden_rows: true,
                batch_rows: 32,
                max_streams: 8,
                draft_streams: true,
                join_tail: true,
                piece_runs: true,
                ..LanesModel::default()
            },
            16,
            15,
        );
        let mut fake = LanesFake::new();
        fake.fail_runs = 1;
        let target = leak_fake(fake);
        let clock = leak_clock();
        let (planner, state) = SeqPlanner::new(100, false);
        target.run_backend();
        let tptr: *const LanesFake = target;
        let host = make_host(cfg, target, clock, 4, Box::new(planner));
        const P1: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
        const P2: [u32; 6] = [2, 7, 1, 8, 2, 8];
        let b1 = ReplyBox::new();
        let b2 = ReplyBox::new();
        let b3 = ReplyBox::new();
        host.submit(
            1,
            Box::new(ApiRequest {
                prompt: &P1,
                max_tokens: 12,
                ..ApiRequest::default()
            }),
            Box::new(b1.clone()),
        )
        .unwrap();
        host.submit(
            2,
            Box::new(ApiRequest {
                prompt: &P2,
                max_tokens: 12,
                ..ApiRequest::default()
            }),
            Box::new(b2.clone()),
        )
        .unwrap();
        let host = host.start();
        assert_eq!(ApiReason::Failed, b1.wait());
        assert_eq!(ApiReason::Failed, b2.wait());
        assert_eq!(0, read_fake(tptr, |f| f.joins)); // no final of theirs ran
        host.submit(
            3,
            Box::new(ApiRequest {
                prompt: &P1,
                max_tokens: 12,
                ..ApiRequest::default()
            }),
            Box::new(b3.clone()),
        )
        .unwrap();
        assert_eq!(ApiReason::Length, b3.wait());
        assert_eq!(12, b3.tokens().len());
        host.stop();
        assert_eq!(1, read_fake(tptr, |f| f.runs));
        let _ = state;
    }

    /// Mirrors `lane_rounds_test.zig:251` test "a failed piece fails its request
    /// alone: its final of the same round does not run, the host keeps serving".
    #[test]
    fn a_failed_piece_fails_its_request_alone_and_its_final_does_not_run() {
        let cfg = leak_config(
            LanesModel {
                exact_width: 16,
                gpu_tokens: true,
                mtp: true,
                speculate: true,
                speculate_early: false,
                drafts: 4,
                window_costs: piece_costs(),
                mtp_step_ms: 0.5,
                hidden_rows: true,
                batch_rows: 32,
                max_streams: 8,
                draft_streams: true,
                join_tail: true,
                ..LanesModel::default()
            },
            16,
            15,
        );
        let mut fake = LanesFake::new();
        fake.fail_pieces = 1;
        let target = leak_fake(fake);
        let clock = leak_clock();
        let (planner, _state) = SeqPlanner::new(100, false);
        target.join_backend();
        let host = make_host(cfg, target, clock, 4, Box::new(planner));
        const P1: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
        const P2: [u32; 6] = [2, 7, 1, 8, 2, 8];
        let b1 = ReplyBox::new();
        let b2 = ReplyBox::new();
        let b3 = ReplyBox::new();
        host.submit(
            1,
            Box::new(ApiRequest {
                prompt: &P1,
                max_tokens: 12,
                ..ApiRequest::default()
            }),
            Box::new(b1.clone()),
        )
        .unwrap();
        host.submit(
            2,
            Box::new(ApiRequest {
                prompt: &P2,
                max_tokens: 12,
                ..ApiRequest::default()
            }),
            Box::new(b2.clone()),
        )
        .unwrap();
        let host = host.start();
        assert_eq!(ApiReason::Failed, b1.wait());
        assert_eq!(ApiReason::Length, b2.wait());
        assert_eq!(12, b2.tokens().len());
        host.submit(
            3,
            Box::new(ApiRequest {
                prompt: &P1,
                max_tokens: 12,
                ..ApiRequest::default()
            }),
            Box::new(b3.clone()),
        )
        .unwrap();
        assert_eq!(ApiReason::Length, b3.wait());
        assert_eq!(12, b3.tokens().len());
        host.stop();
    }

    /// Mirrors `lane_rounds_test.zig:345` test "a failed round ends the prompts
    /// whose finals it never ran: their lanes free, a later request runs".
    #[test]
    fn a_failed_round_ends_the_prompts_whose_finals_it_never_ran() {
        let cfg = leak_config(
            LanesModel {
                exact_width: 8,
                hidden_rows: true,
                ..LanesModel::default()
            },
            8,
            7,
        );
        let mut fake = LanesFake::new();
        fake.fail_round = Some(3);
        let target = leak_fake(fake);
        let clock = leak_clock();
        let (planner, state) = SeqPlanner::new(3, true);
        target.piece_backend();
        let tptr: *const LanesFake = target;
        let host = make_host(cfg, target, clock, 2, Box::new(planner));
        const P1: [u32; 4] = [3, 1, 4, 1];
        const P2: [u32; 10] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
        let b1 = ReplyBox::new();
        let b2 = ReplyBox::new();
        let b3 = ReplyBox::new();
        host.submit(
            1,
            Box::new(ApiRequest {
                prompt: &P1,
                max_tokens: 40,
                ..ApiRequest::default()
            }),
            Box::new(b1.clone()),
        )
        .unwrap();
        host.submit(
            2,
            Box::new(ApiRequest {
                prompt: &P2,
                max_tokens: 12,
                ..ApiRequest::default()
            }),
            Box::new(b2.clone()),
        )
        .unwrap();
        let host = host.start();
        assert_eq!(ApiReason::Failed, b1.wait());
        assert_eq!(ApiReason::Failed, b2.wait());
        host.submit(
            3,
            Box::new(ApiRequest {
                prompt: &P1,
                max_tokens: 12,
                ..ApiRequest::default()
            }),
            Box::new(b3.clone()),
        )
        .unwrap();
        assert_eq!(ApiReason::Length, b3.wait());
        assert_eq!(12, b3.tokens().len());
        host.stop();
        assert_eq!(1 + 3 + 1, read_fake(tptr, |f| f.pieces_run));
        assert_eq!(0, state.lock().unwrap().seqs.len());
        assert_eq!(0, read_fake(tptr, |f| f.lanes_count()));
    }

    struct IdlePlanner;
    impl Planner for IdlePlanner {
        fn begin_admit(&mut self) {}
        fn admit(&mut self, _ask: Ask) -> (Verdict, String) {
            (Verdict::Wait(Wait::EngineBusy), String::new())
        }
        fn admitted(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn arm(&mut self, _key: usize) {}
        fn began(&mut self, _key: usize, _damaged: bool) {}
        fn plan(&mut self, _pieces: &mut Vec<Piece>, _finals: &mut Vec<usize>) -> Result<(), String> {
            Ok(())
        }
        fn left(&mut self, _key: usize) {}
        fn after(&mut self, _piece_s: f64, _decode_s: f64) {}
    }

    /// Mirrors `lane_rounds_test.zig:303` test "a round planner over a backend
    /// without prompt pieces is refused at start".
    #[test]
    fn a_round_planner_over_a_backend_without_prompt_pieces_is_refused_at_start() {
        let cfg = leak_config(
            LanesModel {
                exact_width: 8,
                gpu_tokens: true,
                hidden_rows: true,
                ..LanesModel::default()
            },
            8,
            7,
        );
        let target = leak_fake(LanesFake::new());
        let clock = leak_clock();
        let core = crate::engine::Engine::init(cfg, target, clock);
        let host = Host::new(core, ApiInfo { lanes: 1, ..ApiInfo::default() })
            .with_rounds(Box::new(IdlePlanner));
        assert!(matches!(host.try_start(), Err("PiecesUnsupported")));
    }

    struct TestLearner {
        steps: u32,
    }
    impl Learner for TestLearner {
        fn begin(&mut self, _lesson: &OwnedLesson) -> Result<(), String> {
            self.steps = 0;
            Ok(())
        }
        fn step(&mut self) -> LearnerStep {
            self.steps += 1;
            if self.steps < 3 {
                return LearnerStep::default();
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

    #[derive(Clone, Default)]
    struct LearnBox {
        inner: Arc<Mutex<(Vec<&'static str>, u32, bool)>>,
    }
    impl LearnSink for LearnBox {
        fn event(&mut self, e: LearnEvent<'_>) {
            let mut g = self.inner.lock().unwrap();
            match e {
                LearnEvent::Learned { steps, .. } => {
                    g.0.push("learned");
                    g.1 = steps;
                }
                LearnEvent::Done { .. } => {
                    g.0.push("done");
                    g.2 = true;
                }
                LearnEvent::Progress(_) => {}
            }
        }
    }

    /// Mirrors `lane_rounds_test.zig:230` test "under a round planner a learn
    /// request still steps while no request waits or runs".
    #[test]
    fn under_a_round_planner_a_learn_request_still_steps_while_idle() {
        let cfg = leak_config(
            LanesModel {
                exact_width: 8,
                gpu_tokens: true,
                hidden_rows: true,
                ..LanesModel::default()
            },
            8,
            7,
        );
        let target = leak_fake(LanesFake::new());
        let clock = leak_clock();
        let core = crate::engine::Engine::init(cfg, target.piece_backend(), clock);
        let host = Host::new(core, ApiInfo { lanes: 1, ..ApiInfo::default() })
            .with_rounds(Box::new(IdlePlanner))
            .with_learner(Box::new(TestLearner { steps: 0 }));
        let host = host.start();
        let ids: &'static [u32] = Box::leak(vec![1u32, 2, 3].into_boxed_slice());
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
        let box_ = LearnBox::default();
        let mut sink = box_.clone();
        host.learn(learn, &mut sink).expect("the queue");
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if box_.inner.lock().unwrap().2 {
                break;
            }
            assert!(Instant::now() < until, "LearnNeverFinished");
            std::thread::sleep(Duration::from_millis(1));
        }
        host.stop();
        let g = box_.inner.lock().unwrap();
        assert_eq!(g.0, ["learned", "done"]);
        assert_eq!(g.1, 3);
    }

}
