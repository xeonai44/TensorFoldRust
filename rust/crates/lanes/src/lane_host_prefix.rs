//! The prefix wait: a cut another prompt fills waits to keep it; an identical
//! prompt joins the whole fill.
//!
//! Port of `zig/src/core/lane_host_prefix.zig` (117 lines). Upstream's raw
//! `*const Job` leader pointer becomes the port's shared job handle, so the
//! module needs no raw pointers; the host's `filling` list and cache probes are
//! the safe seams the fill scheduler uses.

use std::sync::{Arc, Mutex};

use crate::cache_modes;
use crate::lane_host::{Job, LaneHost, Shared};
use crate::rows_io::now_ns;
use tensorfold_engine::Request;

/// Nanoseconds in one millisecond.
pub const NS_PER_MS: i128 = 1_000_000;

/// A queued request's wait for `leader` to stand at `at` from `since`;
/// `whole`: it covers the leader's whole fill.
///
/// Upstream: `lane_host_prefix.zig:9  pub const Waiting`.
#[derive(Default)]
pub struct Waiting {
    pub leader: Option<Arc<Mutex<Job>>>,
    pub id: u64,
    pub at: u32,
    pub since: i128,
    pub waited: bool,
    pub whole: bool,
}

/// The wait's bound (TENSORFOLD_PREFIX_WAIT_MS, 0: off) and what it did.
///
/// Upstream: `lane_host_prefix.zig:12  pub const Wait`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wait {
    pub ns: i128,
    /// Requests that waited for another fill's cut.
    pub waits: u64,
    /// Of them, whole-fill joins: identical prompts that waited for a leader's
    /// whole fill.
    pub joins: u64,
    /// Of them, released at the bound with the cut not reached.
    pub timeouts: u64,
}

impl Wait {
    /// Upstream: `lane_host_prefix.zig:18  pub const default_ms`.
    pub const DEFAULT_MS: u32 = 60_000;

    /// Upstream: `lane_host_prefix.zig:20  pub fn fromEnv`.
    pub fn from_env() -> Wait {
        match std::env::var("TENSORFOLD_PREFIX_WAIT_MS") {
            Ok(text) => Wait::from_text(&text),
            Err(_) => Wait::default(),
        }
    }

    /// A bound from its text: whole milliseconds, 0 off; anything else is the
    /// default.
    ///
    /// Upstream: `lane_host_prefix.zig:25  pub fn fromText`.
    pub fn from_text(text: &str) -> Wait {
        let t = text.trim_matches(|c| c == ' ' || c == '\t');
        if t.is_empty() || !t.as_bytes()[0].is_ascii_digit() {
            return Wait::default();
        }
        match t.parse::<u32>() {
            Ok(ms) => Wait {
                ns: i128::from(ms) * NS_PER_MS,
                ..Wait::default()
            },
            Err(_) => Wait::default(),
        }
    }
}

impl Default for Wait {
    fn default() -> Wait {
        Wait {
            ns: i128::from(Self::DEFAULT_MS) * NS_PER_MS,
            waits: 0,
            joins: 0,
            timeouts: 0,
        }
    }
}

/// Whether queued `job` waits for another fill's cut (the host's lock held).
///
/// Upstream: `lane_host_prefix.zig:34  pub fn waiting`.
pub fn waiting(job: &Job) -> bool {
    job.prefix.leader.is_some()
}

/// A request whose states the cache keys by its tokens alone, as the host's
/// lookup does (no pictures).
///
/// Upstream: `lane_host_prefix.zig:93  fn keyed`. The port's `Request` has no
/// embedding/readout, prompt-logprobs, image or audio fields yet, so those
/// checks are absent here as in `lane_host_fetch::keyed`.
fn keyed(r: &Request<'static>) -> bool {
    r.scope == 0 && !r.untaught && !r.cache_key().is_empty()
}

/// The waiter's request facts read under one short job lock.
struct WaiterFacts {
    salt: Option<u64>,
    key: &'static [u32],
    prompt: &'static [u32],
    chunks: &'static [u32],
}

/// The leader's fill facts read under one short job lock.
struct LeaderFacts {
    id: u64,
    reached: u32,
    marks: Vec<u32>,
    salt: Option<u64>,
    key: &'static [u32],
    prompt: &'static [u32],
}

/// Whether filling `l` is the waiter's own prompt: key tokens, raw tokens and
/// spans, no mark consulted (the host's lock held).
///
/// Upstream: `lane_host_prefix.zig:74  fn joinable`.
fn joinable(w: &WaiterFacts, l: &LeaderFacts) -> bool {
    if w.salt != l.salt {
        return false;
    }
    if w.key != l.key {
        return false;
    }
    if w.prompt != l.prompt {
        return false;
    }
    // The port passes no decoded spans to cache lookups yet: both are empty.
    cache_modes::equal(&[], &[], l.prompt.len() as u32)
}

/// Whether `l` holds fewer whole-fill waiters than the admission cap (the
/// host's lock held).
///
/// Upstream: `lane_host_prefix.zig:82  fn room`.
fn room(shared: &Shared, job: &Arc<Mutex<Job>>, leader: &Arc<Mutex<Job>>, leader_id: u64, cap: usize) -> bool {
    let mut held: usize = 0;
    for queued in &shared.queued {
        if Arc::ptr_eq(queued, job) {
            continue;
        }
        let j = queued.lock().unwrap_or_else(|e| e.into_inner());
        if j.prefix.whole
            && j.prefix.id == leader_id
            && j.prefix
                .leader
                .as_ref()
                .is_some_and(|l| Arc::ptr_eq(l, leader))
        {
            held += 1;
        }
    }
    held < cap
}

/// Whether `job`, picked for a lane, waits instead: a cut its lookup would
/// resume, or its own whole fill (the host's lock held).
///
/// Upstream: `lane_host_prefix.zig:39  pub fn waits`.
pub(crate) fn waits_locked(h: &LaneHost, shared: &Shared, job: &Arc<Mutex<Job>>) -> bool {
    let ns = h.prefix.lock().unwrap_or_else(|e| e.into_inner()).ns;
    if ns <= 0 {
        return false;
    }
    if !h.core.lock().unwrap_or_else(|e| e.into_inner()).fills() {
        return false; // a whole-prompt backend has no fill to wait for
    }
    let Some(store) = h.cache.as_ref() else {
        return false;
    };
    let facts = {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        if j.prefix.waited {
            return false; // a request waits once: no cycle
        }
        let r: &Request<'static> = &j.request;
        if !keyed(r) {
            return false;
        }
        WaiterFacts {
            salt: r.cache_salt(),
            key: r.cache_key(),
            prompt: r.prompt,
            chunks: r.chunks,
        }
    };
    let spans: &[cache_modes::Span] = &[];
    let (have, min_gap, most) = {
        let mut s = store.lock().unwrap_or_else(|e| e.into_inner());
        let have = s.prefix_find_at(facts.salt, facts.key, facts.chunks, spans);
        (have, s.prefix_min_gap(), s.prefix_most())
    };
    let least = have.saturating_add(min_gap.max(1)); // a cut this far past what is kept already
    let cap = h.info.lanes as usize;
    let mut best: Option<(Arc<Mutex<Job>>, u64, u32, bool)> = None;
    let mut best_at: u32 = 0;
    for leader in &shared.filling {
        // admitted fills never wait, so the oldest always runs
        let lf = {
            let lj = leader.lock().unwrap_or_else(|e| e.into_inner());
            let r: &Request<'static> = &lj.request;
            if !lj.started
                || lj.prefilled.is_some()
                || r.background
                || !keyed(r)
                || r.cache_salt() != facts.salt
            {
                continue;
            }
            LeaderFacts {
                id: lj.id,
                reached: lj.reached,
                marks: lj.marks.clone(),
                salt: r.cache_salt(),
                key: r.cache_key(),
                prompt: r.prompt,
            }
        };
        // a single-flight join: the leader's prompt is the waiter's own; armed
        // only when its fill keeps anything
        if joinable(&facts, &lf)
            && room(shared, job, leader, lf.id, cap)
            && !lf.marks.is_empty()
            && most != 0
        {
            best = Some((Arc::clone(leader), lf.id, 0, true));
            break; // filling order: the oldest leader
        }
        for &at in &lf.marks {
            if at <= lf.reached || at < least || at <= best_at {
                continue;
            }
            let serves = {
                let s = store.lock().unwrap_or_else(|e| e.into_inner());
                s.prefix_would_serve(facts.key, facts.chunks, spans, lf.key, &[], at)
            };
            if serves {
                best = Some((Arc::clone(leader), lf.id, at, false));
                best_at = at;
            }
        }
    }
    let Some((leader, id, at, whole)) = best else {
        return false;
    };
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    if j.prefix.waited {
        return false;
    }
    j.prefix = Waiting {
        leader: Some(leader),
        id,
        at,
        since: now_ns(),
        waited: true,
        whole,
    };
    let mut w = h.prefix.lock().unwrap_or_else(|e| e.into_inner());
    w.waits += 1;
    if whole {
        w.joins += 1;
    }
    true
}

/// `waits_locked` taking the host's lock itself.
pub fn waits(h: &LaneHost, job: &Arc<Mutex<Job>>) -> bool {
    let shared = h.lock();
    waits_locked(h, &shared, job)
}

/// Waiting requests go on in queue order: the cut stood, the whole fill is
/// done, the leader left, or the bound passed (the host's lock held).
///
/// Upstream: `lane_host_prefix.zig:98  pub fn release`.
pub(crate) fn release_locked(h: &LaneHost, shared: &Shared) {
    let ns = h.prefix.lock().unwrap_or_else(|e| e.into_inner()).ns;
    let mut now: Option<i128> = None;
    let mut timeouts: u64 = 0;
    for job in &shared.queued {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        let Some(leader) = j.prefix.leader.clone() else {
            continue;
        };
        let (id, at, since, whole) = (j.prefix.id, j.prefix.at, j.prefix.since, j.prefix.whole);
        let live = shared.filling.iter().find(|l| Arc::ptr_eq(l, &leader));
        let mut pending = false;
        if let Some(l) = live {
            let lj = l.lock().unwrap_or_else(|e| e.into_inner());
            if lj.id == id {
                pending = if whole {
                    lj.prefilled.is_none()
                } else {
                    lj.reached < at && lj.prefilled.is_none()
                };
            }
        }
        if pending {
            let t = match now {
                Some(t) => t,
                None => {
                    let t = now_ns();
                    now = Some(t);
                    t
                }
            };
            if t - since < ns {
                continue;
            }
            timeouts += 1;
        }
        j.prefix.leader = None;
    }
    if timeouts > 0 {
        let mut w = h.prefix.lock().unwrap_or_else(|e| e.into_inner());
        w.timeouts += timeouts;
    }
}

/// `release_locked` taking the host's lock itself.
pub fn release(h: &LaneHost) {
    let shared = h.lock();
    release_locked(h, &shared);
}

/// Whether every queued request waits for another fill's cut (the host's lock
/// held).
pub(crate) fn holds(shared: &Shared) -> bool {
    !shared.queued.is_empty()
        && shared.queued.iter().all(|job| {
            let j = job.lock().unwrap_or_else(|e| e.into_inner());
            waiting(&j)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `lane_host_prefix_test.zig:216  test "prefix wait:
    /// TENSORFOLD_PREFIX_WAIT_MS is whole milliseconds, 0 off, anything else the
    /// default"`.
    #[test]
    fn lane_host_prefix_wait_max_is_whole_milliseconds_zero_off_anything_else_the_default() {
        let default_ns = i128::from(Wait::DEFAULT_MS) * NS_PER_MS;
        assert_eq!(default_ns, Wait::from_text("").ns);
        assert_eq!(default_ns, Wait::from_text("x").ns);
        assert_eq!(default_ns, Wait::from_text("-5").ns);
        assert_eq!(default_ns, Wait::from_text("1.5").ns);
        assert_eq!(0, Wait::from_text("0").ns);
        assert_eq!(250 * NS_PER_MS, Wait::from_text("250").ns);
        assert_eq!(250 * NS_PER_MS, Wait::from_text(" 250\t").ns);
    }

    /// Upstream: `lane_host_prefix.zig:34` `waiting` and `:98` `release`: a
    /// waiter is held while its leader fills, times out at the bound, and is
    /// released without a timeout when the leader leaves.
    #[test]
    fn lane_host_prefix_release_holds_a_live_leader_times_out_at_the_bound_and_releases_a_gone_leader() {
        let host = LaneHost::test_host(2);
        let leader = host.test_job(1, Box::new(Request::default()));
        let waiter = host.test_job(2, Box::new(Request::default()));
        {
            let mut l = leader.lock().unwrap();
            l.started = true;
        }
        {
            let mut w = waiter.lock().unwrap();
            w.prefix = Waiting {
                leader: Some(Arc::clone(&leader)),
                id: 1,
                at: 8,
                since: now_ns(),
                waited: true,
                whole: false,
            };
        }
        assert!(waiting(&waiter.lock().unwrap()));
        host.test_push_queued(&waiter);
        host.test_push_filling(&leader);

        // the leader has not reached the cut and the bound is far away: the
        // waiter keeps its leader
        release(&host);
        assert!(waiting(&waiter.lock().unwrap()));
        assert_eq!(0, host.prefix_wait().timeouts);

        // at the bound the live leader releases the waiter and counts one
        // timeout
        host.set_prefix_wait_ns(0);
        release(&host);
        assert!(!waiting(&waiter.lock().unwrap()));
        assert_eq!(1, host.prefix_wait().timeouts);

        // a waiter whose leader already left is released without a timeout
        host.set_prefix_wait_ns(60_000 * NS_PER_MS);
        {
            let mut w = waiter.lock().unwrap();
            w.prefix = Waiting {
                leader: Some(Arc::clone(&leader)),
                id: 1,
                at: 8,
                since: now_ns(),
                waited: true,
                whole: true,
            };
        }
        host.lock().filling.clear(); // the leader left the filling list
        release(&host);
        assert!(!waiting(&waiter.lock().unwrap()));
        assert_eq!(1, host.prefix_wait().timeouts);
    }
}
