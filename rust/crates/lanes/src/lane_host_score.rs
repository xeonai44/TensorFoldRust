//! `Engine.score` and `Engine.decide` for a lanes backend that scores: a
//! request thread asks, the engine thread answers between two rounds.
//!
//! Port of `zig/src/core/lane_host_score.zig` (136 lines). Zig's queued `*Ask`
//! points at the asking thread's stack until `done`; here the ask owns copies
//! of its slices and the asking thread waits on the answer condition variable,
//! so the handshake is safe without a raw stack pointer.

use crate::backend::DecideError as BackendDecideError;
use crate::lane_host::LaneHost;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex};
use tensorfold_engine::{DecideError, Decision, ScoreError};

/// One scoring question: a prompt's labels, or a decision's branches.
/// Upstream: `lane_host_score.zig:7  pub const Ask`.
pub struct Ask {
    pub kind: AskKind,
    /// The prompt scored, or the decision's trunk.
    pub prompt: Vec<u32>,
    pub labels: Vec<u32>,
    pub logits: Vec<f64>,
    pub mass: bool,
    pub branches: Vec<Vec<u32>>,
    pub counts: Vec<usize>,
    pub logsumexp: f64,
    /// A decision the backend refused, and its reason (a client's error, not
    /// the engine's).
    pub refused: bool,
    pub problem: String,
    pub failed: bool,
    pub done: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AskKind {
    Score,
    Decide,
}

impl Ask {
    fn score(prompt: &[u32], labels: &[u32], logits: &[f64], mass: bool) -> Ask {
        Ask {
            kind: AskKind::Score,
            prompt: prompt.to_vec(),
            labels: labels.to_vec(),
            logits: logits.to_vec(),
            mass,
            branches: Vec::new(),
            counts: Vec::new(),
            logsumexp: 0.0,
            refused: false,
            problem: String::new(),
            failed: false,
            done: false,
        }
    }

    fn decide(d: &Decision<'_>) -> Ask {
        Ask {
            kind: AskKind::Decide,
            prompt: d.trunk.to_vec(),
            labels: d.labels.to_vec(),
            logits: vec![0.0; d.logits.len()],
            mass: false,
            branches: d.branches.iter().map(|b| b.to_vec()).collect(),
            counts: d.counts.to_vec(),
            logsumexp: 0.0,
            refused: false,
            problem: String::new(),
            failed: false,
            done: false,
        }
    }
}

/// Questions waiting for the engine thread (under the host's lock).
/// Upstream: `lane_host_score.zig:25  pub const Queue`.
pub struct Queue {
    pub asks: Vec<Arc<Mutex<Ask>>>,
    /// askers alone wait here, untimed: the lane thread's timed waits use the
    /// host's own `wake`
    answered: Arc<Condvar>,
}

impl Default for Queue {
    fn default() -> Queue {
        Queue {
            asks: Vec::new(),
            answered: Arc::new(Condvar::new()),
        }
    }
}

/// Engine.score: queued for the engine thread, which runs it between two
/// rounds; Failed when the host is closing.
/// Upstream: `lane_host_score.zig:31  pub fn score`.
pub fn score(
    h: &LaneHost,
    prompt: &[u32],
    labels: &[u32],
    logits: &mut [f64],
    mass: bool,
) -> Result<f64, ScoreError> {
    let ask = Arc::new(Mutex::new(Ask::score(prompt, labels, logits, mass)));
    put(h, &ask).map_err(|_| ScoreError::Failed)?;
    let a = ask.lock().unwrap_or_else(|e| e.into_inner());
    if a.failed {
        return Err(ScoreError::Failed);
    }
    if logits.len() == a.logits.len() {
        logits.copy_from_slice(&a.logits);
    }
    Ok(a.logsumexp)
}

/// Engine.decide: one queued question for every branch, answered as `score`
/// is; text only (no pictures).
/// Upstream: `lane_host_score.zig:39  pub fn decide`.
pub fn decide(h: &LaneHost, d: &mut Decision<'_>) -> Result<(), DecideError> {
    if !d.pictures.is_empty() {
        d.problem = "this engine reads text only: a decision with pictures is not supported".into();
        return Err(DecideError::Refused);
    }
    let ask = Arc::new(Mutex::new(Ask::decide(d)));
    put(h, &ask).map_err(|_| DecideError::Failed)?;
    let a = ask.lock().unwrap_or_else(|e| e.into_inner());
    if a.failed {
        return Err(DecideError::Failed);
    }
    if a.refused {
        d.problem = a.problem.clone();
        return Err(DecideError::Refused);
    }
    if d.logits.len() >= a.logits.len() {
        d.logits[..a.logits.len()].copy_from_slice(&a.logits);
    }
    let mut read = d.trunk.len();
    for b in d.branches {
        read += b.len();
    }
    d.read = read;
    Ok(())
}

/// Queues `ask` for the engine thread and waits for its answer; Err when the
/// host is closing or the answer failed.
/// Upstream: `lane_host_score.zig:57  fn put`.
fn put(h: &LaneHost, ask: &Arc<Mutex<Ask>>) -> Result<(), ()> {
    if h.closing.load(Ordering::Acquire) {
        return Err(());
    }
    h.restore_work().map_err(|_| ())?;
    let mut q = h.scores.lock().unwrap_or_else(|e| e.into_inner());
    if h.closing.load(Ordering::Acquire) {
        return Err(());
    }
    q.asks.push(Arc::clone(ask));
    drop(q);
    h.shared_handle().1.notify_all();
    let mut q = h.scores.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let done = ask.lock().unwrap_or_else(|e| e.into_inner()).done;
        if done {
            break;
        }
        let answered = Arc::clone(&q.answered);
        q = answered.wait(q).unwrap_or_else(|e| e.into_inner());
    }
    Ok(())
}

/// Every queued question answered by the backend (engine thread, between
/// rounds).
/// Upstream: `lane_host_score.zig:69  pub fn answer`.
pub fn answer(h: &LaneHost) {
    let list: Vec<Arc<Mutex<Ask>>> = {
        let mut q = h.scores.lock().unwrap_or_else(|e| e.into_inner());
        if q.asks.is_empty() {
            return;
        }
        std::mem::take(&mut q.asks)
    };
    for arc in &list {
        // a drain's deadline stops the queue: the started score finishes, the
        // rest fail without running
        if h.closing.load(Ordering::Acquire) {
            let mut a = arc.lock().unwrap_or_else(|e| e.into_inner());
            a.failed = true;
            a.done = true;
            continue;
        }
        let (kind, prompt, labels, branches, counts, mut logits, mass) = {
            let a = arc.lock().unwrap_or_else(|e| e.into_inner());
            (
                a.kind,
                a.prompt.clone(),
                a.labels.clone(),
                a.branches.clone(),
                a.counts.clone(),
                a.logits.clone(),
                a.mass,
            )
        };
        let mut failed = false;
        let mut refused = false;
        let mut problem = String::new();
        let mut lse = 0.0;
        {
            let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
            let backend = &mut *core.backend;
            match kind {
                AskKind::Score => {
                    if !backend.has_score() {
                        failed = true;
                    } else {
                        match backend.score(&prompt, &labels, &mut logits, mass) {
                            Ok(v) => lse = v,
                            Err(err) => {
                                eprintln!("lane host: a decision score failed ({err})");
                                failed = true;
                            }
                        }
                    }
                }
                AskKind::Decide => {
                    if !backend.has_score() || !backend.has_decide() {
                        failed = true;
                    } else {
                        let bs: Vec<&[u32]> = branches.iter().map(|b| b.as_slice()).collect();
                        match backend.decide(&prompt, &bs, &counts, &labels, &mut logits) {
                            Ok(()) => {}
                            Err(BackendDecideError::Refused(msg)) => {
                                refused = true;
                                problem = msg;
                            }
                            Err(BackendDecideError::Failed(msg)) => {
                                eprintln!("lane host: a packed decision failed ({msg})");
                                failed = true;
                            }
                        }
                    }
                }
            }
        }
        let mut a = arc.lock().unwrap_or_else(|e| e.into_inner());
        a.logsumexp = lse;
        a.logits = logits;
        a.refused = refused;
        a.problem = problem;
        a.failed = failed;
        a.done = true;
    }
    let q = h.scores.lock().unwrap_or_else(|e| e.into_inner());
    q.answered.notify_all();
}

/// Questions left when the engine stops: each fails.
/// Upstream: `lane_host_score.zig:125  pub fn close`.
pub fn close(h: &LaneHost) {
    h.closing.store(true, Ordering::Release);
    let asks = {
        let mut q = h.scores.lock().unwrap_or_else(|e| e.into_inner());
        let asks = std::mem::take(&mut q.asks);
        for arc in &asks {
            let mut a = arc.lock().unwrap_or_else(|e| e.into_inner());
            a.failed = true;
            a.done = true;
        }
        q.answered.notify_all();
        asks
    };
    let _ = asks;
    h.shared_handle().1.notify_all();
}

/// Questions waiting for the engine thread (the idle test's term).
pub(crate) fn pending(h: &LaneHost) -> usize {
    h.scores
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .asks
        .len()
}
