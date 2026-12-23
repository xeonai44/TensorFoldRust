//! A lane host's status counts: running and waiting requests, the 2 s decode
//! and prompt rates, each stream's tokens.
//!
//! Port of `zig/src/core/lane_host_status.zig`'s state and readers. Upstream
//! publishes plain data under a seqlock so a reader never takes the host's
//! lock; the same code in Rust would be a data race (undefined behaviour), so
//! the publication is one short mutex here (ADR-076) -- readers still never
//! take the host's lock.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tensorfold_engine::engine::Status;

/// The window the decode and prompt rates average over.
pub const WINDOW: Duration = Duration::from_secs(2);

/// Tokens a round landed, and when.
///
/// Upstream: `lane_host_status.zig:8  pub const Mark`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    pub at: Instant,
    pub tokens: u64,
}

/// The state a status read copies.
#[derive(Default)]
struct Inner {
    /// The rounds' marks, oldest first.
    decoded: Vec<Mark>,
    /// Each live stream's tokens.
    live: Vec<u32>,
    /// Generated tokens held by the live streams.
    generated: u64,
    /// The last prompt pass's rate and when it reported.
    prefill_rate: f64,
    prefill_at: Option<Instant>,
}

/// The status state: the counts behind one short lock, the round-wait counter
/// and the engine thread's identity.
///
/// Upstream: `lane_host_status.zig:67  pub const State` (its seqlock and slots
/// are the port's mutex, ADR-076).
pub struct StatusState {
    inner: Mutex<Inner>,
    round_waits: AtomicU64,
    engine_running: AtomicBool,
    engine: Mutex<Option<std::thread::ThreadId>>,
}

impl Default for StatusState {
    fn default() -> Self {
        StatusState::new()
    }
}

impl StatusState {
    pub fn new() -> StatusState {
        StatusState {
            inner: Mutex::new(Inner::default()),
            round_waits: AtomicU64::new(0),
            engine_running: AtomicBool::new(false),
            engine: Mutex::new(None),
        }
    }

    /// Rounds the engine thread spent waiting for the host's lock.
    ///
    /// Upstream: `lane_host_status.zig:77  round_waits`.
    pub fn round_waits(&self) -> u64 {
        self.round_waits.load(Ordering::Relaxed)
    }

    /// The engine thread's id, so its lock acquisitions can be told from the
    /// others'.
    ///
    /// Upstream: `lane_host_status.zig:85  pub fn engineStart`.
    pub fn engine_start(&self) {
        *self.engine.lock().unwrap() = Some(std::thread::current().id());
        self.engine_running.store(true, Ordering::Release);
    }

    /// Whether this is the engine thread, whose wait for the host's lock is
    /// counted; false when the caller must lock as anyone else.
    ///
    /// Upstream: `lane_host_status.zig:91  pub fn takeEngineLock`.
    pub fn engine_wait(&self) -> bool {
        if !self.engine_running.load(Ordering::Acquire)
            || *self.engine.lock().unwrap() != Some(std::thread::current().id())
        {
            return false;
        }
        self.round_waits.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// `n` tokens delivered now; marks older than the window drop.
    ///
    /// Upstream: `lane_host_status.zig:191  pub fn noteDecoded` (the load
    /// ledger's count rides with the load module).
    pub fn note_decoded(&self, n: u64, now: Instant) {
        let mut g = self.inner.lock().unwrap();
        g.decoded.retain(|m| now.duration_since(m.at) <= WINDOW);
        g.decoded.push(Mark { at: now, tokens: n });
    }

    /// Each started stream's context and generated tokens, for the next read.
    ///
    /// Upstream: `lane_host_status.zig:210  pub fn noteLive` (the cache and
    /// disk snapshots wait on their status modules).
    pub fn note_live(&self, tokens: Vec<u32>, generated: u64) {
        let mut g = self.inner.lock().unwrap();
        g.live = tokens;
        g.generated = generated;
    }

    /// The prompt pass's rate and when it reported.
    ///
    /// Upstream: `lane_host_status.zig:149  st.prefill_rate` and `:150
    /// st.prefill_at`.
    pub fn note_prefill(&self, rate: f64, at: Instant) {
        let mut g = self.inner.lock().unwrap();
        g.prefill_rate = rate;
        g.prefill_at = Some(at);
    }

    /// Copies the counts into a status read: the streams' tokens (at most the
    /// caller's buffer), the 2 s decode and prompt rates and the generated
    /// tokens. The running and waiting counts are the host's.
    ///
    /// Upstream: `lane_host_status.zig:12  pub fn read` (the seqlock's copy is
    /// the mutex, ADR-076).
    pub fn read(&self, out: &mut Status, stream_tokens: &mut [u32], now: Instant) {
        let g = self.inner.lock().unwrap();
        let mut tokens: u64 = 0;
        for m in &g.decoded {
            if now.duration_since(m.at) <= WINDOW {
                tokens += m.tokens;
            }
        }
        let n = stream_tokens.len().min(g.live.len());
        stream_tokens[..n].copy_from_slice(&g.live[..n]);
        out.streams = n;
        out.decode_tokens_per_second = tokens as f64 / WINDOW.as_secs_f64();
        out.prefill_tokens_per_second = match g.prefill_at {
            Some(at) if now.duration_since(at) <= WINDOW => g.prefill_rate,
            _ => 0.0,
        };
        out.generation_tokens = g.generated;
    }

    /// Every count gone when the host stops.
    ///
    /// Upstream: `lane_host_status.zig:100  pub fn freeSlots`.
    pub fn free(&self) {
        *self.inner.lock().unwrap() = Inner::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rates count only marks inside the window, the live tokens copy
    /// truncated, and a free empties it.
    #[test]
    fn the_status_counts_its_window_and_copies_the_live_tokens() {
        let st = StatusState::new();
        let now = Instant::now();
        st.note_decoded(4, now);
        st.note_decoded(6, now);
        st.note_decoded(100, now - WINDOW - Duration::from_millis(1)); // too old
        st.note_live(vec![7, 8, 9], 12);
        st.note_prefill(50.0, now);
        let mut out = Status::default();
        let mut buf = [0u32; 2];
        st.read(&mut out, &mut buf, now);
        assert_eq!(buf, [7, 8]);
        assert_eq!((out.streams, out.generation_tokens), (2, 12));
        assert_eq!(out.decode_tokens_per_second, 5.0); // ten tokens over two seconds
        assert_eq!(out.prefill_tokens_per_second, 50.0);
        // a prompt rate older than the window reads zero
        let mut out = Status::default();
        st.read(&mut out, &mut [], now + WINDOW + Duration::from_millis(1));
        assert_eq!(out.prefill_tokens_per_second, 0.0);
        assert_eq!(out.decode_tokens_per_second, 0.0);
        st.free();
        let mut out = Status::default();
        st.read(&mut out, &mut buf, now);
        assert_eq!((out.streams, out.generation_tokens), (0, 0));
    }

    /// Only the engine thread's wait is counted, and only once it started.
    #[test]
    fn the_engine_threads_wait_is_counted() {
        let st = StatusState::new();
        assert!(!st.engine_wait());
        st.engine_start();
        assert!(st.engine_wait());
        assert_eq!(st.round_waits(), 1);
    }
}
