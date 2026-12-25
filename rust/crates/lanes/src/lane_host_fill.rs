//! Prefer foreground and least remaining prefill work, with bounded waiting for every admitted fill.
//!
//! Port of `zig/src/core/lane_host_fill.zig`'s settings and scheduler core.
//! The host currently runs stepped fills synchronously in `admit_one`, so the
//! queue-stepping half (`run`, `step`, `fill_at`, the srpt steps) waits on the
//! shared fill queue; the ordering, remaining-work and share arithmetic below
//! is upstream's and is exercised by the ported walks.

use crate::lane_host::{Job, LaneHost};
use std::sync::Mutex;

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
    #[expect(dead_code, reason = "the long-only pick waits on the shared fill queue run")]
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
