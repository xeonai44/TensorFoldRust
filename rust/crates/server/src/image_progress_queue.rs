//! Bounded image-only progress handed from an engine thread to the request's
//! writer.
//!
//! Port of `zig/src/server/image_progress_queue.zig` (102 lines): the
//! 200-frame queue, strict step/preview validation, terminal state, and
//! cancel-and-wait.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use tensorfold_engine::image::ImagePreview;
use tensorfold_engine::{
    Engine, Event, EventSink, Finished, Id, ImageObserver, Reason,
};

/// One published step; a due preview's bytes are copied so they outlive the
/// call.
///
/// Upstream: `Frame` (image_progress_queue.zig:5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub step: u32,
    pub total: u32,
    pub preview: Option<PreviewFrame>,
}

/// The owned preview bytes of a [`Frame`].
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

/// Bounded image-only progress handed from an engine thread to the request's
/// writer.
///
/// Upstream: `Queue` (image_progress_queue.zig:9). It is an `Arc` inside so
/// the engine's observer and sink can own clones while the request reads
/// `next`.
#[derive(Clone)]
pub struct Queue {
    inner: Arc<Inner>,
}

impl Queue {
    /// Upstream: struct initializer fields `steps` and `preview_interval`.
    #[must_use]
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
    #[must_use]
    pub fn observer(&self) -> QueueObserver {
        QueueObserver {
            queue: self.clone(),
        }
    }

    /// The engine's sink for this queue. Upstream: `sink`.
    #[must_use]
    pub fn sink(&self) -> QueueSink {
        QueueSink {
            queue: self.clone(),
        }
    }

    fn fail(s: &mut State, changed: &Condvar, message: &str) -> bool {
        s.problem = Some(message.to_string());
        s.cancelled = true;
        changed.notify_all();
        false
    }

    fn publish(&self, step: u32, total: u32, preview: Option<&ImagePreview<'_>>) -> bool {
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
            return Self::fail(
                &mut s,
                &inner.changed,
                "the image engine reported invalid step progress",
            );
        }
        let due = inner.preview_interval > 0 && step % inner.preview_interval == 0;
        if due != preview.is_some() {
            return Self::fail(
                &mut s,
                &inner.changed,
                "the image engine did not honor preview_interval",
            );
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
                return Self::fail(
                    &mut s,
                    &inner.changed,
                    "the image preview exceeds the 128-side or 81920-byte limit",
                );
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
    #[must_use]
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

impl ImageObserver for QueueObserver {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
