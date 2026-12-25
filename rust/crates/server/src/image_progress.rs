//! Image progress: a bounded queue from the engine thread to the request's SSE
//! writer, the shared submission refusals, and the OpenAI `image_generation.*`
//! event payload builders.
//!
//! Port of `zig/src/server/images_progress.zig` (64 lines),
//! `image_progress_queue.zig` (102 lines) and `image_progress_wire.zig` (76
//! lines). The route's socket writer (`Conn`/`sse`) and `generate` loop belong
//! with the image route module; this file carries the owned queue state machine
//! and the exact JSON payloads the route emits.

use crate::errors::Refused;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use tensorfold_engine::image::{ImagePreview, ImageSubmitError};
use tensorfold_engine::{Engine, Event, EventSink, Finished, Id, Reason};

/// One published step; a due preview's bytes are copied so they outlive the call.
///
/// Upstream: `Frame` (image_progress_queue.zig:5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub step: u32,
    pub total: u32,
    pub preview: Option<PreviewFrame>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreviewFrame {
    pub png: Vec<u8>,
    pub width: u16,
    pub height: u16,
}

/// What `next` returns: one frame if any, the terminal state and any problem.
///
/// Upstream: `Read` (image_progress_queue.zig:6).
#[derive(Clone, Debug)]
pub struct Read {
    pub frame: Option<Frame>,
    pub finished: bool,
    pub reason: Reason,
    pub message: String,
    pub problem: Option<String>,
}

struct State {
    cancelled: bool,
    frames: VecDeque<Frame>,
    published: usize,
    finished: bool,
    reason: Reason,
    message: String,
    problem: Option<String>,
}

struct Inner {
    steps: u32,
    preview_interval: u32,
    state: Mutex<State>,
    changed: Condvar,
}

/// Bounded image-only progress handed from an engine thread to the request's writer.
///
/// Upstream: `Queue` (image_progress_queue.zig:9). It is an `Arc` inside so the
/// engine's observer and sink can own clones while the request reads `next`.
#[derive(Clone)]
pub struct Queue {
    inner: Arc<Inner>,
}

impl Queue {
    /// Upstream: struct initializer fields `steps` and `preview_interval`.
    pub fn new(steps: u32, preview_interval: u32) -> Queue {
        Queue {
            inner: Arc::new(Inner {
                steps,
                preview_interval,
                state: Mutex::new(State {
                    cancelled: false,
                    frames: VecDeque::new(),
                    published: 0,
                    finished: false,
                    reason: Reason::Stop,
                    message: String::new(),
                    problem: None,
                }),
                changed: Condvar::new(),
            }),
        }
    }

    /// The engine's observer for this queue. Upstream: `observer`.
    pub fn observer(&self) -> QueueObserver {
        QueueObserver {
            queue: self.clone(),
        }
    }

    /// The engine's sink for this queue. Upstream: `sink`.
    pub fn sink(&self) -> QueueSink {
        QueueSink {
            queue: self.clone(),
        }
    }

    fn publish(
        &self,
        step: u32,
        total: u32,
        preview: Option<&ImagePreview<'_>>,
    ) -> bool {
        let inner = &*self.inner;
        let mut s = inner.state.lock().unwrap();
        if s.cancelled || s.finished {
            return false;
        }
        if total != inner.steps
            || step != s.published as u32 + 1
            || step > total
            || s.published == 200
        {
            s.problem = Some("the image engine reported invalid step progress".into());
            s.cancelled = true;
            inner.changed.notify_all();
            return false;
        }
        let due = inner.preview_interval > 0 && step % inner.preview_interval == 0;
        if due != preview.is_some() {
            s.problem = Some("the image engine did not honor preview_interval".into());
            s.cancelled = true;
            inner.changed.notify_all();
            return false;
        }
        let mut frame = Frame {
            step,
            total,
            preview: None,
        };
        if let Some(p) = preview {
            if p.width == 0
                || p.height == 0
                || p.width > ImagePreview::MAX_SIDE
                || p.height > ImagePreview::MAX_SIDE
                || p.png.is_empty()
                || p.png.len() > ImagePreview::MAX_BYTES
            {
                s.problem = Some("the image preview exceeds the 128-side or 81920-byte limit".into());
                s.cancelled = true;
                inner.changed.notify_all();
                return false;
            }
            frame.preview = Some(PreviewFrame {
                png: p.png.to_vec(),
                width: p.width,
                height: p.height,
            });
        }
        s.frames.push_back(frame);
        s.published += 1;
        inner.changed.notify_all();
        true
    }

    fn event(&self, event: Event<'_>) {
        let Event::Finished(Finished {
            reason, message, ..
        }) = event
        else {
            return;
        };
        let inner = &*self.inner;
        let mut s = inner.state.lock().unwrap();
        if s.finished {
            return;
        }
        s.reason = reason;
        s.message = message;
        if s.reason != Reason::Failed
            && s.reason != Reason::Cancelled
            && s.published != inner.steps as usize
        {
            s.problem = Some("the image engine finished before reporting every step".into());
        }
        s.finished = true;
        inner.changed.notify_all();
    }

    /// The next frame or terminal state; waits up to 50ms when idle.
    ///
    /// Upstream: `next` (image_progress_queue.zig:67).
    pub fn next(&self) -> Read {
        let inner = &*self.inner;
        let mut s = inner.state.lock().unwrap();
        if s.frames.is_empty() && !s.finished && s.problem.is_none() {
            let (guard, _) = inner
                .changed
                .wait_timeout(s, Duration::from_millis(50))
                .unwrap();
            s = guard;
        }
        let frame = s.frames.pop_front();
        Read {
            frame,
            finished: s.finished,
            reason: s.reason,
            message: s.message.clone(),
            problem: s.problem.clone(),
        }
    }

    /// Cancels at the next step and waits for the engine's finished event.
    ///
    /// Upstream: `cancelAndWait` (image_progress_queue.zig:83).
    pub fn cancel_and_wait(&self, engine: &dyn Engine, id: Id) {
        self.cancel_and_wait_with(|| engine.cancel(id));
    }

    /// As `cancel_and_wait`, with the engine's cancel call as a closure.
    pub fn cancel_and_wait_with(&self, cancel: impl FnOnce()) {
        let inner = &*self.inner;
        {
            let mut s = inner.state.lock().unwrap();
            s.cancelled = true;
            if !s.finished {
                drop(s);
                cancel();
                s = inner.state.lock().unwrap();
            } else {
                return;
            }
            while !s.finished {
                s = inner.changed.wait(s).unwrap();
            }
        }
    }

    /// Upstream: `freeFrame` (image_progress_queue.zig:91). Frames own their
    /// preview bytes here, so dropping is the whole free.
    pub fn free_frame(frame: Frame) {
        drop(frame);
    }
}

/// The engine's observer handle over a [`Queue`].
pub struct QueueObserver {
    queue: Queue,
}

impl tensorfold_engine::ImageObserver for QueueObserver {
    fn publish(&mut self, step: u32, total: u32, preview: Option<ImagePreview<'_>>) -> bool {
        self.queue.publish(step, total, preview.as_ref())
    }

    fn preview_interval(&self) -> u32 {
        self.queue.inner.preview_interval
    }
}

/// The engine's sink handle over a [`Queue`].
pub struct QueueSink {
    queue: Queue,
}

impl EventSink for QueueSink {
    fn event(&mut self, _id: Id, event: Event<'_>) {
        self.queue.event(event);
    }
}

/// The refusal for an engine that would not take a picture, the same for whole replies and streams; busy is counted.
///
/// Upstream: `submitRefused` (images_progress.zig:9). `ledger` is the server's
/// load ledger; Busy counts `.engine_busy` under it.
pub fn submit_refused(
    ledger: Option<&crate::load_ledger::Ledger>,
    e: ImageSubmitError,
) -> Refused {
    match e {
        ImageSubmitError::Busy => {
            if let Some(l) = ledger {
                l.refused(crate::load_ledger::reasons::Refusal::EngineBusy);
            }
            Refused::capacity("the engine is busy; retry shortly")
        }
        ImageSubmitError::Closed => Refused::capacity("the scheduler is closed"),
        ImageSubmitError::InvalidRequest => {
            Refused::request("the engine refused this image request's prompt, size or steps")
        }
        ImageSubmitError::Unsupported => {
            Refused::capacity("this model does not serve images")
        }
    }
}

fn item(index: usize, seed: u64, kind: &str) -> Map<String, Value> {
    let mut out = Map::new();
    out.insert("type".into(), Value::String(kind.to_string()));
    out.insert("index".into(), json!(index));
    out.insert("seed".into(), json!(seed));
    out
}

/// Standard base64 with padding (upstream `std.base64.standard.Encoder`).
pub fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// One `image_generation.progress` event payload.
///
/// Upstream: `Writer.progress` (image_progress_wire.zig:29).
pub fn progress_value(index: usize, seed: u64, step: u32, total: u32) -> Value {
    let mut out = item(index, seed, "image_generation.progress");
    out.insert("step".into(), json!(step));
    out.insert("total_steps".into(), json!(total));
    Value::Object(out)
}

/// One `image_generation.partial_image` event payload.
///
/// Upstream: `Writer.preview` (image_progress_wire.zig:38).
pub fn preview_value(
    index: usize,
    seed: u64,
    step: u32,
    total: u32,
    interval: u32,
    picture: &ImagePreview<'_>,
) -> Value {
    let mut out = item(index, seed, "image_generation.partial_image");
    out.insert(
        "partial_image_index".into(),
        json!(step / interval - 1),
    );
    out.insert("step".into(), json!(step));
    out.insert("total_steps".into(), json!(total));
    out.insert("width".into(), json!(picture.width));
    out.insert("height".into(), json!(picture.height));
    out.insert(
        "b64_json".into(),
        Value::String(base64_encode(picture.png)),
    );
    Value::Object(out)
}

/// One `image_generation.completed` event payload.
///
/// Upstream: `Writer.completed` (image_progress_wire.zig:48).
pub fn completed_value(index: usize, seed: u64, png: &[u8]) -> Value {
    let mut out = item(index, seed, "image_generation.completed");
    out.insert("b64_json".into(), Value::String(base64_encode(png)));
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::ImageObserver;

    fn preview(step: u32, png_len: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; png_len.max(12)];
        bytes[..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        bytes[8..12].copy_from_slice(&step.to_le_bytes());
        bytes.truncate(png_len.max(12));
        bytes
    }

    fn preview_of(bytes: &[u8], width: u16) -> ImagePreview<'_> {
        ImagePreview {
            png: bytes,
            width,
            height: 64,
        }
    }

    /// Port-added: every step is published in order, and `next` delivers each
    /// before the finished event; the engine's borrowed preview is copied.
    #[test]
    fn every_step_is_published_in_order_and_the_preview_is_copied() {
        let q = Queue::new(5, 0);
        let mut observer = q.observer();
        for step in 1..=5 {
            assert!(observer.publish(step, 5, None));
        }
        q.event(Event::Finished(Finished {
            reason: Reason::Stop,
            ..Finished::default()
        }));
        for step in 1..=5 {
            let read = q.next();
            let frame = read.frame.expect("a frame");
            assert_eq!(frame.step, step);
            assert_eq!(frame.total, 5);
            assert!(frame.preview.is_none());
        }
        let read = q.next();
        assert!(read.frame.is_none());
        assert!(read.finished);
        assert_eq!(read.reason, Reason::Stop);
        assert_eq!(read.problem, None);

        // requested previews are copied at the interval
        let q = Queue::new(5, 2);
        let mut observer = q.observer();
        assert_eq!(observer.preview_interval(), 2);
        for step in 1..=5 {
            let due = step % 2 == 0;
            let bytes = preview(step, 12);
            let p = preview_of(&bytes, 64);
            assert!(observer.publish(step, 5, if due { Some(p) } else { None }));
            // the source is overwritten after publish, as the fake does
        }
        let f1 = q.next().frame.unwrap();
        assert!(f1.preview.is_none());
        let f2 = q.next().frame.unwrap();
        let p = f2.preview.expect("a preview");
        assert_eq!(p.width, 64);
        assert_eq!(&p.png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(u32::from_le_bytes(p.png[8..12].try_into().unwrap()), 2);
        let f3 = q.next().frame.unwrap();
        assert!(f3.preview.is_none());
        let f4 = q.next().frame.unwrap();
        let p = f4.preview.expect("a preview");
        assert_eq!(u32::from_le_bytes(p.png[8..12].try_into().unwrap()), 4);
    }

    /// Port-added: invalid engine steps, missing previews, over-limit previews
    /// and early finishes set the exact problem messages with no final image.
    #[test]
    fn invalid_steps_missing_previews_over_limit_previews_and_early_finish_fail_by_name() {
        let q = Queue::new(5, 1);
        let mut observer = q.observer();
        assert!(!observer.publish(0, 5, None));
        assert_eq!(
            q.next().problem.as_deref(),
            Some("the image engine reported invalid step progress")
        );

        let q = Queue::new(5, 1);
        let mut observer = q.observer();
        assert!(!observer.publish(1, 5, None));
        assert_eq!(
            q.next().problem.as_deref(),
            Some("the image engine did not honor preview_interval")
        );

        let q = Queue::new(5, 1);
        let mut observer = q.observer();
        let bytes = preview(1, 12);
        assert!(!observer.publish(1, 5, Some(preview_of(&bytes, 129))));
        assert_eq!(
            q.next().problem.as_deref(),
            Some("the image preview exceeds the 128-side or 81920-byte limit")
        );

        let q = Queue::new(5, 0);
        let mut observer = q.observer();
        assert!(observer.publish(1, 5, None));
        assert!(observer.publish(2, 5, None));
        q.event(Event::Finished(Finished {
            reason: Reason::Stop,
            ..Finished::default()
        }));
        let _ = q.next();
        let _ = q.next();
        let read = q.next();
        assert!(read.finished);
        assert_eq!(
            read.problem.as_deref(),
            Some("the image engine finished before reporting every step")
        );
    }

    /// Port-added: a full 200-step queue preserves every progress and preview.
    #[test]
    fn a_full_200_step_queue_preserves_every_progress_and_preview() {
        let q = Queue::new(200, 1);
        let mut observer = q.observer();
        for step in 1..=200 {
            let bytes = preview(step, 12);
            assert!(observer.publish(step, 200, Some(preview_of(&bytes, 64))));
        }
        // a 201st would exceed the queue's bound
        let bytes = preview(201, 12);
        assert!(!observer.publish(201, 200, Some(preview_of(&bytes, 64))));
        let mut seen = 0;
        while let Some(frame) = q.next().frame {
            seen += 1;
            assert_eq!(frame.step, seen);
            assert!(frame.preview.is_some());
        }
        assert_eq!(seen, 200);
    }

    /// Port-added: a failed step reports Failed with its message, and
    /// cancel_and_wait cancels once and waits for finished.
    #[test]
    fn failed_finish_reports_message_and_cancel_and_wait_cancels_and_waits() {
        let q = Queue::new(5, 0);
        q.event(Event::Finished(Finished {
            reason: Reason::Failed,
            message: "fake denoising failed".into(),
            ..Finished::default()
        }));
        let read = q.next();
        assert!(read.finished);
        assert_eq!(read.reason, Reason::Failed);
        assert_eq!(read.message, "fake denoising failed");
        assert!(read.problem.is_none());

        let q = Queue::new(5, 0);
        let q2 = q.clone();
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            q2.event(Event::Finished(Finished {
                reason: Reason::Cancelled,
                ..Finished::default()
            }));
        });
        let mut cancelled = false;
        q.cancel_and_wait_with(|| cancelled = true);
        handle.join().unwrap();
        assert!(cancelled);
        assert!(q.next().finished);
    }

    /// Port-added: the wire payloads carry the exact fields and base64 bytes
    /// (`image_generation.progress` / `partial_image` / `completed`).
    #[test]
    fn wire_payloads_have_the_openai_event_names_and_fields() {
        let p = progress_value(0, 7, 1, 5);
        assert_eq!(p["type"], "image_generation.progress");
        assert_eq!(p["index"], 0);
        assert_eq!(p["seed"], 7);
        assert_eq!(p["step"], 1);
        assert_eq!(p["total_steps"], 5);

        let png = b"\x89PNG\r\n\x1a\nABCD";
        let p = preview_value(1, 7, 2, 5, 2, &ImagePreview {
            png,
            width: 64,
            height: 64,
        });
        assert_eq!(p["type"], "image_generation.partial_image");
        assert_eq!(p["partial_image_index"], 0);
        assert_eq!(p["step"], 2);
        assert_eq!(p["width"], 64);
        assert_eq!(p["b64_json"], base64_encode(png));
        assert_eq!(base64_encode(b"Man"), "TWFu");
        assert_eq!(base64_encode(b"Ma"), "TWE=");
        assert_eq!(base64_encode(b"M"), "TQ==");

        let p = completed_value(0, 7, png);
        assert_eq!(p["type"], "image_generation.completed");
        assert_eq!(p["b64_json"], base64_encode(png));
    }

    /// Port-added: `submit_refused` maps every engine refusal to its exact
    /// status and message. Upstream: images_progress.zig:9.
    #[test]
    fn submit_refusals_keep_their_statuses_and_messages() {
        let busy = submit_refused(None, ImageSubmitError::Busy);
        assert_eq!(busy.status(), 503);
        assert_eq!(busy.message, "the engine is busy; retry shortly");
        let closed = submit_refused(None, ImageSubmitError::Closed);
        assert_eq!((closed.status(), closed.message.as_str()), (503, "the scheduler is closed"));
        let invalid = submit_refused(None, ImageSubmitError::InvalidRequest);
        assert_eq!(
            (invalid.status(), invalid.message.as_str()),
            (400, "the engine refused this image request's prompt, size or steps")
        );
        let unsupported = submit_refused(None, ImageSubmitError::Unsupported);
        assert_eq!(
            (unsupported.status(), unsupported.message.as_str()),
            (503, "this model does not serve images")
        );
        let ledger = crate::load_ledger::Ledger::new();
        let _ = submit_refused(Some(&ledger), ImageSubmitError::Busy);
    }
}
