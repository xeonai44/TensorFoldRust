//! Prefer foreground and least remaining prefill work, with bounded waiting for every admitted fill.
//!
//! Port of `zig/src/core/lane_host_fill.zig`: the settings, the ordering,
//! remaining-work and share arithmetic, and the shared fill queue (`run`,
//! `policy_run`, `fill_at`, `step`, `long_step`, `srpt_step`, `between`).

use crate::lane_host::{Job, LaneHost};
use crate::stream::Stream;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub use crate::lane_host_decode_share as decode_share; // --decode-share: the flag/env/default resolution and its tests

pub const PREFERENCE_ROUNDS: usize = 8;

/// After eight skipped choices, oldest wait wins; each fill runs within eight plus the admitted lane count.
pub fn next(h: &LaneHost) -> Option<usize> {
    let at = pick(h, Among::All)?;
    Some(took(h, at))
}

/// Fill `at` taken: its wait starts over, every other one's grows.
fn took(h: &LaneHost, at: usize) -> usize {
    let jobs = crate::lane_host::filling_jobs(h);
    for (i, job) in jobs.iter().enumerate() {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        j.fill_wait = if i == at { 0 } else { j.fill_wait.saturating_add(1) };
    }
    at
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Among {
    All,
    Short,
    Long,
}

/// The fill `next` takes among `among`, its waits untouched; None when none waits.
fn pick(h: &LaneHost, among: Among) -> Option<usize> {
    let jobs = crate::lane_host::filling_jobs(h);
    let reports_fill = h.reports_fill();
    let mut found: Option<usize> = None;
    for (i, job) in jobs.iter().enumerate() {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        if among != Among::All && short(&j) != (among == Among::Short) {
            continue;
        }
        let Some(at) = found else {
            found = Some(i);
            continue;
        };
        let best = jobs[at].lock().unwrap_or_else(|e| e.into_inner());
        let aged = j.fill_wait >= PREFERENCE_ROUNDS;
        let best_aged = best.fill_wait >= PREFERENCE_ROUNDS;
        let better = if aged != best_aged {
            aged
        } else if aged {
            j.fill_wait > best.fill_wait
        } else if j.request.background != best.request.background {
            !j.request.background
        } else {
            remaining(h, &j, reports_fill) < remaining(h, &best, reports_fill)
        };
        if better {
            found = Some(i);
        }
    }
    found
}

fn remaining(_h: &LaneHost, j: &Job, reports_fill: bool) -> u64 {
    let Some(stream) = j.stream.as_ref() else {
        return 0;
    };
    let completed = if j.fill_began && reports_fill {
        stream
            .cached
            .max(stream.fill_at.load(std::sync::atomic::Ordering::Relaxed))
    } else if !j.fill_began && !stream.reuse_failed {
        // an unstarted job's cache hit is known at admission; a rejected restore leaves the whole prompt
        stream.cached.max(stream.reuse.at)
    } else {
        stream.cached
    };
    (stream.prompt_len as u64).saturating_sub(u64::from(completed))
}

fn remaining_job(h: &LaneHost, job: &Arc<Mutex<Job>>) -> u64 {
    let reports_fill = h.reports_fill();
    let j = job.lock().unwrap_or_else(|e| e.into_inner());
    remaining(h, &j, reports_fill)
}

/// Takes `job` off the filling list, wherever it is.
pub fn unfill(h: &LaneHost, job: &std::sync::Arc<Mutex<Job>>) {
    h.lock().filling.retain(|j| !std::sync::Arc::ptr_eq(j, job));
}

/// Prompt steps' share p of wall time beside decoders (TENSORFOLD_PREFILL_SHARE): a step of t owes them t (1 - p) / p.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Share {
    pub p: f64,
    /// decode time owed before the next step of a long prompt
    pub debt_ns: i64,
    /// prompt rows a visit fills beside decoders before their round (TENSORFOLD_PREFILL_BUDGET; 0: none)
    pub rows: u64,
    /// long prompts' order and chunk rows (TENSORFOLD_PREFILL_POLICY, policyRun); Stock: the default order and cuts
    pub policy: Policy,
    /// TENSORFOLD_PREFILL_TOKENS: a policy's rows a visit, clamped to [min_tokens, max_tokens]
    pub tokens: u32,
    /// the row hint policyRun set for the call in flight (capRows); 0 outside its calls
    pub call_rows: u32,
    /// the share came from an engine default
    pub defaulted: bool,
    /// the env's TENSORFOLD_PREFILL_SHARE is set
    pub env_share: bool,
}

impl Default for Share {
    fn default() -> Share {
        Share {
            p: 1.0,
            debt_ns: 0,
            rows: 0,
            policy: Policy::Stock,
            tokens: Share::DEFAULT_TOKENS,
            call_rows: 0,
            defaulted: false,
            env_share: false,
        }
    }
}

/// Upstream: `lane_host_fill.zig:75  pub const Policy = enum { stock, fcfs };`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Stock,
    Fcfs,
}

impl Share {
    pub const SHORT_ROWS: u64 = 512;
    /// fcfs at 2048 stalls decoders ~1.7 s a chunk (8192: ~5.9 s) for ~+13% last TTFT at N=8 x 14336
    pub const DEFAULT_TOKENS: u32 = 2048;
    pub const MIN_TOKENS: u32 = 64;
    /// 2 x flashnext Metal's prompt step (PMAX 8192), the most one staggered call takes (a solo 14336-row prompt is one 2 x 7168 call)
    pub const MAX_TOKENS: u32 = 16384;
    /// below it a step's debt is minutes of decoding, and is no share
    pub const MIN_SHARE: f64 = 0.01;
    /// an engine default's share and cap arm only past this many rows left to fill
    pub const DEFAULT_ARM_ROWS: u64 = 32768;

    /// Upstream: `lane_host_fill.zig:82  pub fn fromEnv`.
    pub fn from_env() -> Share {
        Share::from_env_with(&process_env)
    }

    /// `fromEnv` over a supplied environment reader (the safe seam for tests).
    pub fn from_env_with(get: &dyn Fn(&str) -> Option<String>) -> Share {
        let share_text = get("TENSORFOLD_PREFILL_SHARE");
        let mut s: Share = if let Some(text) = &share_text {
            let p = match env_share_value(text) {
                Some(p) => p,
                None => Share::from_text(text).p,
            };
            Share {
                p: if (Share::MIN_SHARE..=1.0).contains(&p) { p } else { 1.0 },
                ..Share::default()
            }
        } else {
            Share::default()
        };
        s.env_share = share_text.is_some();
        if let Some(text) = get("TENSORFOLD_PREFILL_BUDGET") {
            s.rows = match env_u32(&text) {
                Some(n) => u64::from(n),
                None => Share::budget(&text),
            };
        }
        if let Some(text) = get("TENSORFOLD_PREFILL_POLICY") {
            s.policy = Share::policy_of(&text);
        }
        if let Some(text) = get("TENSORFOLD_PREFILL_TOKENS") {
            let n = env_u32(&text).unwrap_or_else(|| Share::budget(&text) as u32);
            s.tokens = if n == 0 {
                Share::DEFAULT_TOKENS
            } else {
                n.clamp(Share::MIN_TOKENS, Share::MAX_TOKENS)
            };
        }
        s
    }

    /// `fcfs`; anything else is the default order.
    pub fn policy_of(text: &str) -> Policy {
        if text.trim_matches(|c| c == ' ' || c == '\t') == "fcfs" {
            Policy::Fcfs
        } else {
            Policy::Stock
        }
    }

    /// Whole rows clamped to [min_tokens, max_tokens]; no number is the default.
    pub fn tokens_of(text: &str) -> u32 {
        let n = Share::budget(text);
        if n == 0 {
            Share::DEFAULT_TOKENS
        } else {
            (n.min(u64::from(Share::MAX_TOKENS)) as u32).max(Share::MIN_TOKENS)
        }
    }

    /// A share from its text: anything but a number in [min_share, 1] is the default, 1.
    pub fn from_text(text: &str) -> Share {
        match text.parse::<f64>() {
            Ok(p) => Share {
                p: if (Share::MIN_SHARE..=1.0).contains(&p) { p } else { 1.0 },
                ..Share::default()
            },
            Err(_) => Share::default(),
        }
    }

    /// A row budget from its text: whole rows; 0 or anything else is none.
    pub fn budget(text: &str) -> u64 {
        let t = text.trim_matches(|c| c == ' ' || c == '\t');
        parse_whole_u32(t).map(u64::from).unwrap_or(0)
    }

    /// A step that took `ns` while `decoding` streams were live: the decode time it owes them.
    pub fn stepped(&mut self, ns: i64, decoding: bool) {
        let p = self.p;
        self.stepped_at(ns, decoding, p);
    }

    /// `stepped` with this step's own share `p` (TENSORFOLD_PREFILL_ORDER=srpt varies it a step at a time).
    pub fn stepped_at(&mut self, ns: i64, decoding: bool, p: f64) {
        if p >= 1.0 || !decoding {
            return;
        }
        let owed = (ns as f64) * (1.0 - p) / p;
        let cap = (i64::MAX / 2) as f64;
        let add = owed.min(cap) as i64;
        self.debt_ns = self.debt_ns.saturating_add(add);
    }

    /// A decode round of `ns` pays the debt down.
    pub fn rounded(&mut self, ns: i64) {
        self.debt_ns = self.debt_ns.saturating_sub(ns).max(0);
    }
}

/// The process environment reader (`std::env::var`; unset and non-UTF-8 are None).
pub(crate) fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Zig `std.fmt.parseInt(u32, t, 10)`: digits with underscores between digits.
fn parse_whole_u32(t: &str) -> Option<u32> {
    let bytes = t.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_digit() {
        return None;
    }
    let mut digits = String::with_capacity(t.len());
    for (i, &c) in bytes.iter().enumerate() {
        if c == b'_' {
            let before = i > 0 && bytes[i - 1].is_ascii_digit();
            let after = i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
            if !before || !after {
                return None;
            }
        } else if c.is_ascii_digit() {
            digits.push(char::from(c));
        } else {
            return None;
        }
    }
    digits.parse::<u32>().ok()
}

/// The strict environment table's value for TENSORFOLD_PREFILL_SHARE: a
/// finite positive real at most 1, untrimmed.
fn env_share_value(text: &str) -> Option<f64> {
    let p = text.parse::<f64>().ok()?;
    if !p.is_finite() || p <= 0.0 || p > 1.0 {
        return None;
    }
    Some(p)
}

/// The strict environment table's value for a whole U32 row (trim " \t",
/// first digit, then Zig's whole-number parse).
fn env_u32(text: &str) -> Option<u32> {
    let t = text.trim_matches(|c| c == ' ' || c == '\t');
    if t.is_empty() {
        return None;
    }
    parse_whole_u32(t)
}

/// --decode-share's chunk hint: the cap fires only where a family declares chunk_invariant; not `Share.short_rows`.
pub const DECODE_CAP_ROWS: u32 = 512;

/// `short` as upstream: a prompt whose whole pass is at most `short_rows` rows
/// (a long prompt's last rows are not).
fn short(j: &Job) -> bool {
    let Some(stream) = j.stream.as_ref() else {
        return true;
    };
    (stream.prompt_len as u64).saturating_sub(u64::from(stream.cached)) <= Share::SHORT_ROWS
}

/// Only chunk-invariant backends can take a scheduler cut in place of their own.
///
/// Upstream: `lane_host_fill.zig:304  pub fn capRows`.
pub fn cap_rows(h: &LaneHost, rows: u64) -> u32 {
    if !h.chunk_invariant() {
        return 0;
    }
    let share = h.share();
    if share.policy != Policy::Stock && share.call_rows > 0 {
        return share.call_rows; // policyRun's hint for the call in flight
    }
    if !h.decode_cap() {
        return 0;
    }
    if share.defaulted && rows < Share::DEFAULT_ARM_ROWS {
        return 0; // the engine's default arms only past the threshold
    }
    if share.p >= 1.0 {
        return 0;
    }
    if h.runnable() > 0 { DECODE_CAP_ROWS } else { 0 }
}

/// A long prompt's step runs now: none owed, or nothing decoding.
///
/// Upstream: `lane_host_fill.zig:314  pub fn due`.
pub fn due(h: &LaneHost) -> bool {
    h.share().debt_ns <= 0 || h.runnable() == 0
}

/// Streams the next decode round runs: unfinished and not paused.
///
/// Upstream: `lane_host_fill.zig:319  pub fn runnable`.
pub fn runnable(h: &LaneHost) -> usize {
    h.runnable()
}

/// Prompts before the next round: none waiting is main's round; short ones go
/// whole; then a long one's step when due.
///
/// Upstream: `lane_host_fill.zig:139  pub fn run`.
pub fn run(h: &Arc<LaneHost>) {
    let filling_len = h.lock().filling.len();
    if filling_len == 0 || runnable(h) == 0 {
        h.share.lock().unwrap_or_else(|e| e.into_inner()).debt_ns = 0; // owed to streams that ended or paused: no one's
    }
    if filling_len == 0 {
        return;
    }
    if h.share().policy != Policy::Stock {
        return policy_run(h); // opt-in only; the default path below
    }
    let budget = h.share().rows;
    let mut used: u64 = 0; // rows filled while a stream could decode: the budget counts no others
    // an aged long prompt's step first, when due: under a budget, short arrivals could spend every visit's rows
    let first = if budget > 0 && runnable(h) > 0 && due(h) {
        aged_long(h)
    } else {
        None
    };
    if let Some(at) = first {
        used = long_step(h, at);
        between(h);
    }
    // short prompts back to back, as a whole pass at admission went: a burst of them waits on no decode round
    let mut burst: usize = 0; // a lane count of short prompts begun, then a round: replies ending with their prompt free lanes without end
    // picked among the short ones alone: an aged long prompt's step waits on its debt, not they on it
    while let Some(at) = pick(h, Among::Short) {
        if budget > 0 && used >= budget {
            return; // the budget's rows are in: the decoders' round comes first
        }
        if !fill_began_at(h, at) {
            if burst == h.info.lanes as usize && (runnable(h) > 0 || pick(h, Among::Long).is_some()) {
                break;
            }
            burst += 1;
        }
        let counted = budget > 0 && runnable(h) > 0; // a stream that opened earlier in this visit waits from here
        let rows = step(h, at);
        if counted {
            used = used.saturating_add(rows);
        }
        between(h);
    }
    if first.is_some() || (budget > 0 && used >= budget) {
        return; // one long step a visit at most, as before
    }
    let Some(at) = pick(h, Among::Long) else {
        return;
    };
    if !due(h) {
        return;
    }
    let _ = long_step(h, at);
}

fn fill_began_at(h: &Arc<LaneHost>, at: usize) -> bool {
    let job = match h.lock().filling.get(at) {
        Some(job) => Arc::clone(job),
        None => return false,
    };
    job.lock().unwrap_or_else(|e| e.into_inner()).fill_began
}

/// TENSORFOLD_PREFILL_POLICY=fcfs: short prompts as by default (no budget), then
/// one chunk of the oldest long prompt.
///
/// Upstream: `lane_host_fill.zig:172  fn policyRun`.
fn policy_run(h: &Arc<LaneHost>) {
    let mut burst: usize = 0;
    while let Some(at) = pick(h, Among::Short) {
        if !fill_began_at(h, at) {
            if burst == h.info.lanes as usize && (runnable(h) > 0 || pick(h, Among::Long).is_some()) {
                break;
            }
            burst += 1;
        }
        let _ = step(h, at);
        between(h);
    }
    if !due(h) {
        return; // TENSORFOLD_PREFILL_SHARE's debt, per visit
    }
    let Some(at) = oldest_long(h) else {
        return;
    };
    // `tokens` rows while a stream decodes; alone, the engine's own cut, as without the policy
    let call_rows = if runnable(h) > 0 { h.share().tokens } else { 0 };
    h.share.lock().unwrap_or_else(|e| e.into_inner()).call_rows = call_rows;
    let _ = long_step(h, at);
    h.share.lock().unwrap_or_else(|e| e.into_inner()).call_rows = 0;
}

/// First long prompt in `filling` (admission order: admitOne appends).
///
/// Upstream: `lane_host_fill.zig:190  fn oldestLong`.
fn oldest_long(h: &LaneHost) -> Option<usize> {
    let jobs = crate::lane_host::filling_jobs(h);
    for (i, job) in jobs.iter().enumerate() {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        if !short(&j) {
            return Some(i);
        }
    }
    None
}

/// Long prompt `pick` takes after `PREFERENCE_ROUNDS` choices; None otherwise.
///
/// Upstream: `lane_host_fill.zig:195  fn agedLong`.
fn aged_long(h: &LaneHost) -> Option<usize> {
    let at = pick(h, Among::Long)?;
    let jobs = crate::lane_host::filling_jobs(h);
    let job = jobs.get(at)?;
    let waited = job.lock().unwrap_or_else(|e| e.into_inner()).fill_wait;
    (waited >= PREFERENCE_ROUNDS).then_some(at)
}

/// Between two prompt calls: cancels, then queued requests into free lanes.
///
/// Upstream: `lane_host_fill.zig:200  fn between`.
fn between(h: &Arc<LaneHost>) {
    crate::lane_host_end::take_cancels(h);
    while crate::lane_host::admit_one(h) {}
}

/// Filling job `at`'s next prompt chunk: the other streams' rounds run between
/// chunks, not after the prompt.
///
/// Upstream: `lane_host_fill.zig:206  fn fillAt`.
fn fill_at(h: &Arc<LaneHost>, at: usize) {
    let job = match h.lock().filling.get(at) {
        Some(job) => Arc::clone(job),
        None => return,
    };
    let (first, id, seq, from) = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        let first = !j.fill_began;
        j.fill_began = true;
        let from = j.stream.as_ref().map_or(0, |s| {
            if first {
                s.cached as usize
            } else {
                s.fill_at.load(std::sync::atomic::Ordering::Relaxed) as usize
            }
        });
        (first, j.id, j.seq, from)
    };
    // the trace's line, from what the job holds before the call can end it
    // (lane_host_fill.zig:210); written last, after any completion
    let trace = h.trace_handle();
    let mut line = trace
        .as_ref()
        .map(|t| crate::lane_trace::Event::fill(t, id, seq, from));
    crate::lane_host_load::calling(h, &job);
    let cap = cap_rows(h, remaining_job(h, &job)); // the engine's default caps only past the threshold rows
    let ptr = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        match j.stream.as_mut() {
            Some(s) => &mut **s as *mut Stream<'static>,
            None => {
                drop(j);
                unfill(h, &job);
                return;
            }
        }
    };
    let result = {
        let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the job owns its boxed stream and keeps it alive across the
        // call; the hook/progress closures re-enter the host with it.
        unsafe { core.fill_stream_committed(ptr, first, cap) }
    };
    match result {
        Err(e) => {
            if let (Some(t), Some(e)) = (&trace, line.as_mut()) {
                e.failed(
                    job.lock()
                        .unwrap_or_else(|x| x.into_inner())
                        .stream
                        .as_ref()
                        .map_or(0, |s| {
                            s.fill_at.load(std::sync::atomic::Ordering::Relaxed) as usize
                        }),
                );
                t.end(e);
            }
            fail_fill(h, &job, e);
        }
        Ok(done) => {
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            // A backend restores a kept state in its pass's first call: the
            // store gets it back now, not at the pass's end (lane_host_fill.zig:227).
            if first && j.restore_settled() {
                crate::lane_host::reported(h, &mut j, ptr);
            }
            if crate::lane_host::refuses_handover_locked(h, &mut j) {
                // #2349: before any round can send a token of the fresh prefill
                drop(j);
                if let (Some(t), Some(e)) = (&trace, line.as_mut()) {
                    t.end(e);
                }
                crate::lane_host_end::drop_job(
                    h,
                    &job,
                    crate::lane_host::HANDOVER_REFUSED_REASON,
                );
                return;
            }
            crate::lane_host_load::progress(h, &mut j);
            if let Some(e) = line.as_mut() {
                e.rows_to = match j.stream.as_ref() {
                    Some(s) if done => s.prompt_len,
                    Some(s) => s
                        .fill_at
                        .load(std::sync::atomic::Ordering::Relaxed)
                        .max(s.cached)
                        .min(s.prompt_len as u32) as usize,
                    None => 0,
                };
            }
            if !done {
                let (filled, total, cached) = match j.stream.as_ref() {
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
                    crate::lane_host_progress::chunk(&mut j, filled, total, cached);
                }
                drop(j);
                if let (Some(t), Some(e)) = (&trace, line.as_mut()) {
                    t.end(e);
                }
                return;
            }
            drop(j);
            unfill(h, &job);
            let began = job.lock().unwrap_or_else(|e| e.into_inner()).began;
            crate::lane_host::prefilled(h, &job, began, ptr);
            let finished = crate::lane_host::deliver(h, &job);
            if finished {
                h.lock()
                    .admitted
                    .retain(|j| !Arc::ptr_eq(j, &job));
            }
            crate::lane_host_load::publish(h);
            if let (Some(t), Some(e)) = (&trace, line.as_mut()) {
                t.end(e);
            }
        }
    }
}

/// A prompt pass that failed in the fill queue (`lane_host_fill.zig:217`).
fn fail_fill(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>, e: crate::Error) {
    match e {
        crate::Error::Cancelled => {
            crate::lane_host_end::cancel_released(h, job);
        }
        crate::Error::LaneMemory => {
            // A lane's memory is not free yet: the job goes back to the
            // queue's front and runs once a lane ends (lane_host.zig:447).
            job.lock().unwrap_or_else(|err| err.into_inner()).stream = None;
            crate::lane_host_end::requeue(h, job);
        }
        other => {
            crate::lane_host_end::drop_failed_error(h, job, &other);
        }
    }
}

/// Fill `at`'s next call: the rows it advanced (all it had, if it left the list);
/// no progress shown spends any budget.
///
/// Upstream: `lane_host_fill.zig:250  pub fn step`.
pub fn step(h: &Arc<LaneHost>, at: usize) -> u64 {
    let job = match h.lock().filling.get(at) {
        Some(job) => Arc::clone(job),
        None => return u64::MAX,
    };
    // a first call's kept state borrowed again first: its rows are counted from what it resumes
    crate::lane_host_kept_state::reborrow(h, &job);
    let before = remaining_job(h, &job);
    let taken = took(h, at);
    fill_at(h, taken);
    // the call can finish, cancel or requeue the job: it is read again only while it is still filling
    let after = if h.lock().filling.iter().any(|j| Arc::ptr_eq(j, &job)) {
        remaining_job(h, &job)
    } else {
        0
    };
    let advanced = before.saturating_sub(after);
    if advanced > 0 { advanced } else { u64::MAX }
}

/// A long prompt's step, timed while its share owes decoders a part of it; its
/// rows as `step` counts them.
///
/// Upstream: `lane_host_fill.zig:264  fn longStep`.
pub fn long_step(h: &Arc<LaneHost>, at: usize) -> u64 {
    let decoding = runnable(h) > 0;
    if h.srpt().on {
        return srpt_step(h, at, decoding);
    }
    let job = match h.lock().filling.get(at) {
        Some(job) => Arc::clone(job),
        None => return u64::MAX,
    };
    // as step's: its share and srpt read the rows it has left after it
    crate::lane_host_kept_state::reborrow(h, &job);
    let remaining_rows = remaining_job(h, &job);
    let share = h.share();
    // an engine default shares only while the prompt has the threshold's rows left; the flag shares every long prompt
    let p = if share.defaulted && remaining_rows < Share::DEFAULT_ARM_ROWS {
        1.0
    } else {
        share.p
    };
    // timed on the host, so a step owed to decoders ends on the GPU; at p = 1 none is owed, and no earlier mark stays
    set_settle_step(&job, decoding && p < 1.0);
    if p >= 1.0 {
        return step(h, at);
    }
    let t0 = Instant::now();
    let rows = step(h, at);
    let ns = t0.elapsed().as_nanos() as i64;
    h.share
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stepped_at(ns, decoding, p);
    rows
}

fn set_settle_step(job: &Arc<Mutex<Job>>, settle: bool) {
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = j.stream.as_mut() {
        s.settle_step = settle;
    }
}

/// TENSORFOLD_PREFILL_ORDER=srpt: a step timed always, its share the floor when
/// a reply has less work left.
///
/// Upstream: `lane_host_fill.zig:280  fn srptStep`.
fn srpt_step(h: &Arc<LaneHost>, at: usize, decoding: bool) -> u64 {
    let job = match h.lock().filling.get(at) {
        Some(job) => Arc::clone(job),
        None => return u64::MAX,
    };
    let (remaining_rows, prompt_rows, fill_lent_ns) = {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        let rows = remaining(h, &j, h.reports_fill());
        let prompt_rows = j
            .stream
            .as_ref()
            .map_or(0, |s| (s.prompt_len as u64).saturating_sub(u64::from(s.cached)));
        (rows, prompt_rows, j.fill_lent_ns)
    };
    let srpt = h.srpt();
    let mut buf = [0i64; 64];
    let left_len = {
        let core = h.core.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the engine thread holds the core lock and every live stream
        // pointer is valid under the crate's invariants.
        let left = unsafe { crate::lane_host_srpt::reply_tokens_ptrs(&srpt, &core.live, &mut buf) };
        left.len()
    };
    let first =
        srpt.decode_first(remaining_rows, &buf[..left_len]) && srpt.lends(prompt_rows, fill_lent_ns);
    let share = h.share();
    let base = if share.defaulted && remaining_rows < Share::DEFAULT_ARM_ROWS {
        1.0
    } else {
        share.p
    };
    let p = srpt.share(first, base, h.decode_cap() && share.p >= 1.0);
    set_settle_step(&job, decoding && p < 1.0);
    let t0 = Instant::now();
    let rows = step(h, at);
    let ns = t0.elapsed().as_nanos() as i64;
    // no progress shown is no sample; a backend that never reports shows a whole prompt at its last step
    let reports_fill = h.reports_fill();
    let rows_sampled = if rows == u64::MAX || !reports_fill { 0 } else { rows };
    h.srpt
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .filled(rows_sampled, ns);
    if first && decoding && p < 1.0 {
        let still_filling = h.lock().filling.iter().any(|j| Arc::ptr_eq(j, &job));
        if still_filling {
            job.lock().unwrap_or_else(|e| e.into_inner()).fill_lent_ns +=
                (ns as f64) * (1.0 - p) / p;
        }
    }
    h.share
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .stepped_at(ns, decoding, p);
    rows
}

