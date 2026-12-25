//! Serialized lesson events and an independent heartbeat while writing or
//! a learner unit is blocked.
//!
//! Port of `zig/src/server/slide_stream.zig` (118 lines). The upstream
//! connection write becomes an axum SSE channel; the heartbeat thread
//! holds the same lock and emits a `progress` frame every `interval_ms`
//! until ended, so a blocked learner unit still reaches the client.
//!
//! Port-added note: the upstream `check` also asks the socket whether the
//! peer is gone (`Conn.peerGone`). Axum owns the connection, so the port
//! reports a closed channel (`Sender::is_closed`) in its place.

use axum::response::sse::Event as SseEvent;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use tokio::sync::mpsc::UnboundedSender;

pub type Frame = Result<SseEvent, Infallible>;

/// The shared state the heartbeat thread and the request thread read and
/// write under one lock (upstream `Out`'s mutex-protected fields).
#[derive(Default)]
struct Shared {
    open: bool,
    ended: bool,
    id: u32,
    phase: String,
    at: u32,
    of: u32,
}

/// The lesson stream writer (upstream `slide_stream.zig:9 Out`).
pub struct Out {
    tx: UnboundedSender<Frame>,
    shared: Arc<Mutex<Shared>>,
    cond: Arc<Condvar>,
    thread: Option<std::thread::JoinHandle<()>>,
    interval_ms: u64,
}

impl Out {
    /// A stream over `tx` with no heartbeat until [`Out::start`].
    pub fn new(tx: UnboundedSender<Frame>) -> Out {
        Out {
            tx,
            shared: Arc::new(Mutex::new(Shared {
                open: true,
                phase: "writing".to_string(),
                ..Shared::default()
            })),
            cond: Arc::new(Condvar::new()),
            thread: None,
            interval_ms: 5000,
        }
    }

    /// Start before any model generation; failure refuses the lesson
    /// instead of silently losing its heartbeat (upstream `Out.start`).
    pub fn start(&mut self, interval_ms: u64) -> std::io::Result<()> {
        self.interval_ms = interval_ms;
        let shared = self.shared.clone();
        let cond = self.cond.clone();
        let tx = self.tx.clone();
        let interval = interval_ms.max(1);
        let handle = std::thread::Builder::new()
            .name("slide-heartbeat".to_string())
            .spawn(move || beat(shared, cond, tx, interval))?;
        self.thread = Some(handle);
        Ok(())
    }

    /// Stop the heartbeat thread and wait for it (upstream `Out.stop`).
    pub fn stop(&mut self) {
        if let Some(handle) = self.thread.take() {
            {
                let mut s = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                s.ended = true;
            }
            self.cond.notify_all();
            let _ = handle.join();
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Shared> {
        self.shared.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn send(&self, event: SseEvent) -> bool {
        if self.tx.send(Ok(event)).is_err() {
            self.lock().open = false;
            false
        } else {
            true
        }
    }

    /// Whether the stream is closed or its client left (upstream
    /// `Out.check`).
    pub fn check(&self) -> bool {
        let s = self.lock();
        !s.open || self.tx.is_closed()
    }

    /// Whether the client still listens (upstream's `Gone.check`).
    pub fn alive(&self) -> bool {
        !self.check()
    }

    /// A new stage: the heartbeat's phase resets to `phase`, and a
    /// `progress` frame goes out (upstream `Out.stage`).
    pub fn stage(&self, id: u32, phase: &str) {
        {
            let mut s = self.lock();
            s.id = id;
            s.phase = phase.to_string();
            s.at = 0;
            s.of = 0;
        }
        self.event(
            "progress",
            json!({"id": id, "phase": phase, "at": 0, "of": 0}),
        );
    }

    /// A learner unit's progress: update the heartbeat and emit the
    /// event (upstream `Out.progress`).
    pub fn progress(&self, id: u32, p: &tensorfold_engine::learn::LearnProgress<'_>) {
        {
            let mut s = self.lock();
            s.id = id;
            s.phase = p.phase.name().to_string();
            s.at = p.at;
            s.of = p.of;
        }
        let loss = ((p.loss as f64) * 10.0).round() / 10.0;
        self.event(
            "progress",
            json!({
                "id": id,
                "phase": p.phase.name(),
                "at": p.at,
                "of": p.of,
                "loss": loss,
            }),
        );
    }

    /// Serialize one event under the lock; a failed send marks the
    /// stream closed (upstream `Out.event`).
    pub fn event(&self, kind: &str, fields: Value) {
        let s = self.lock();
        if !s.open {
            return;
        }
        drop(s);
        let ev = SseEvent::default()
            .event(kind)
            .data(crate::json_write::dumps(&fields));
        self.send(ev);
    }

    /// Stop the heartbeat, then send `[DONE]` and close (upstream
    /// `Out.done`).
    pub fn done(&mut self) {
        self.stop();
        if self.lock().open {
            self.send(SseEvent::default().data("[DONE]"));
        }
        self.lock().open = false;
    }

    /// A failed event, then done (upstream `Out.fail`).
    pub fn fail(&mut self, message: &str) {
        self.event("failed", json!({ "message": message }));
        self.done();
    }

    /// The heartbeat frame raw body (upstream `beat`'s bufPrint).
    pub fn heartbeat_frame(id: u32, phase: &str, at: u32, of: u32) -> String {
        format!(
            "event: progress\ndata: {{\"id\":{id},\"phase\":\"{phase}\",\"at\":{at},\"of\":{of},\"heartbeat\":true}}\n\n"
        )
    }
}

fn beat(
    shared: Arc<Mutex<Shared>>,
    cond: Arc<Condvar>,
    tx: UnboundedSender<Frame>,
    interval_ms: u64,
) {
    loop {
        let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
        if !s.ended {
            let (guard, _) = cond
                .wait_timeout(s, Duration::from_millis(interval_ms))
                .unwrap_or_else(|e| e.into_inner());
            s = guard;
        }
        if s.ended {
            return;
        }
        if !s.open || tx.is_closed() {
            s.open = false;
            return;
        }
        let frame = Out::heartbeat_frame(s.id, &s.phase, s.at, s.of);
        drop(s);
        // the frame is JSON text, valid behind the `data:` field
        let body = frame
            .strip_prefix("event: progress\ndata: ")
            .and_then(|rest| rest.strip_suffix("\n\n"))
            .unwrap_or("{\"heartbeat\":true}");
        let event = SseEvent::default().event("progress").data(body);
        if tx.send(Ok(event)).is_err() {
            let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
            s.open = false;
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(rx: &mut tokio::sync::mpsc::UnboundedReceiver<Frame>) -> Vec<String> {
        let mut out = Vec::new();
        while let Ok(Ok(ev)) = rx.try_recv() {
            out.push(format!("{ev:?}").replace("\\\"", "\""));
        }
        out
    }

    /// Mirrors `slide_stream_test.zig` "lesson stream: learner progress
    /// reaches the SSE connection".
    #[test]
    fn lesson_stream_learner_progress_reaches_the_sse_connection() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let out = Out::new(tx);
        let progress = tensorfold_engine::learn::LearnProgress {
            phase: tensorfold_engine::learn::LearnPhase::Fitting,
            at: 3,
            of: 7,
            loss: 0.25,
            neurons: &[],
        };
        out.progress(1, &progress);
        let frames = collect(&mut rx);
        assert_eq!(frames.len(), 1);
        assert!(frames[0].contains("progress"), "{}", frames[0]);
        assert!(frames[0].contains("\"phase\": \"fitting\""), "{}", frames[0]);
        assert!(frames[0].contains("\"at\": 3"), "{}", frames[0]);
        assert!(frames[0].contains("\"of\": 7"), "{}", frames[0]);
        assert!(frames[0].contains("\"loss\": 0.3"), "{}", frames[0]);
    }

    /// Mirrors `slide_stream_test.zig` "lesson stream: heartbeat precedes a
    /// blocked unit and stops before DONE".
    #[test]
    fn lesson_stream_heartbeat_precedes_a_blocked_unit_and_stops_before_done() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut out = Out::new(tx);
        out.start(10).unwrap();
        std::thread::sleep(Duration::from_millis(35));
        let first = collect(&mut rx);
        assert!(!first.is_empty(), "heartbeat must arrive while blocked");
        assert!(first[0].contains("progress"), "{}", first[0]);
        assert!(first[0].contains("\"heartbeat\":true"), "{}", first[0]);
        assert!(first[0].contains("\"phase\":\"writing\""), "{}", first[0]);
        out.done();
        let mut rest = collect(&mut rx);
        let last = rest.pop().expect("DONE sent");
        assert!(last.contains("[DONE]"), "{last}");
        assert!(!out.alive());
    }

    /// Port-added: stage resets the heartbeat's progress counters and
    /// emits a zeroed progress frame.
    #[test]
    fn stage_resets_counters_and_emits_progress() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut out = Out::new(tx);
        out.progress(
            4,
            &tensorfold_engine::learn::LearnProgress {
                phase: tensorfold_engine::learn::LearnPhase::Checking,
                at: 2,
                of: 9,
                loss: 1.0,
                neurons: &[],
            },
        );
        out.stage(4, "writing");
        let frames = collect(&mut rx);
        assert_eq!(frames.len(), 2);
        assert!(frames[1].contains("\"phase\": \"writing\""), "{}", frames[1]);
        assert!(frames[1].contains("\"at\": 0"), "{}", frames[1]);
        assert!(frames[1].contains("\"of\": 0"), "{}", frames[1]);
        let _ = &mut out;
    }
}
