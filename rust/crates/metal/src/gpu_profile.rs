//! Diagnostic class timings: split command buffers, wait for each span
//! and keep ordinary encoders when disabled.
//!
//! Port of `zig/src/core/gpu_profile.zig` (73 lines). An enabled
//! `begin` opens its own command buffer's compute pass (the caller's
//! encodes ride the scope's encoder); its `end` closes, commits, waits
//! and buckets the GPU seconds by class and shape. A disabled or absent
//! trace's scope is inert — the caller's own encoder keeps its work.
//! macOS-gated with the Metal surface.

#![cfg(target_os = "macos")]

use crate::sync::{CommandBuffer, OwnedPass};
use crate::Queue;
use std::sync::{Arc, Mutex};

/// The diagnostic classes, in upstream's declaration order (upstream
/// gpu_profile.zig:4 Class).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Dense,
    Norm,
    Xsum,
    Embedding,
    Copy,
    Activation,
    GdnPrepare,
    GdnScan,
    GdnGate,
    StatePublish,
    AttentionPrepare,
    Attention,
    Drafter,
    Route,
    Experts,
}

impl Class {
    pub(crate) fn index(self) -> usize {
        match self {
            Class::Dense => 0,
            Class::Norm => 1,
            Class::Xsum => 2,
            Class::Embedding => 3,
            Class::Copy => 4,
            Class::Activation => 5,
            Class::GdnPrepare => 6,
            Class::GdnScan => 7,
            Class::GdnGate => 8,
            Class::StatePublish => 9,
            Class::AttentionPrepare => 10,
            Class::Attention => 11,
            Class::Drafter => 12,
            Class::Route => 13,
            Class::Experts => 14,
        }
    }
}

pub const CLASSES: usize = 15;
/// The shape buckets a trace keeps (upstream's `shapes: [32]Shape`).
pub const MAX_SHAPES: usize = 32;

/// One shape bucket: the dims and the calls/GPU seconds summed over
/// them (upstream gpu_profile.zig:5 Shape).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shape {
    pub n: usize,
    pub k: usize,
    pub sk: usize,
    pub bits: u8,
    pub calls: u64,
    pub gpu_seconds: f64,
}

/// The counters a trace and its open scopes share (upstream's fields
/// the Scope writes through its `trace` pointer).
#[derive(Default)]
struct State {
    shapes: [Shape; MAX_SHAPES],
    shape_count: usize,
    shapes_overflow: bool,
    calls: [u64; CLASSES],
    seconds: [f64; CLASSES],
}

/// The diagnostic trace (upstream gpu_profile.zig:6 Trace). The queue
/// rides the enabled trace only; a disabled trace owns none, exactly as
/// upstream's `undefined` queue is never touched.
pub struct Trace {
    queue: Option<Queue>,
    state: Arc<Mutex<State>>,
    enabled: bool,
}

impl Trace {
    pub fn new(queue: Queue, enabled: bool) -> Trace {
        Trace {
            queue: Some(queue),
            state: Arc::new(Mutex::new(State::default())),
            enabled,
        }
    }

    /// A trace that records nothing (upstream's `Trace{ .queue =
    /// undefined }` with `enabled` unset).
    pub fn disabled() -> Trace {
        Trace {
            queue: None,
            state: Arc::new(Mutex::new(State::default())),
            enabled: false,
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// The class calls and GPU seconds so far (the reads the report
    /// walks make).
    pub fn snapshot(&self) -> (Vec<Shape>, [u64; CLASSES], [f64; CLASSES], bool) {
        let s = self.state.lock().unwrap();
        (
            s.shapes[..s.shape_count].to_vec(),
            s.calls,
            s.seconds,
            s.shapes_overflow,
        )
    }

    fn begin(&self, kind: Class, shape: Option<Shape>) -> Scope {
        if !self.enabled {
            return Scope {
                pass: None,
                state: Arc::clone(&self.state),
                kind,
                shape,
                closed: true,
            };
        }
        let queue = self.queue.as_ref().expect("an enabled trace owns its queue");
        let cb = CommandBuffer::from_queue(queue);
        let pass = OwnedPass::compute(cb);
        Scope {
            pass: Some(pass),
            state: Arc::clone(&self.state),
            kind,
            shape,
            closed: false,
        }
    }
}

/// One profiled span (upstream gpu_profile.zig:11 Scope). The caller
/// encodes through `encoder()`; `end` closes, commits, waits and
/// counts.
pub struct Scope {
    pass: Option<OwnedPass>,
    state: Arc<Mutex<State>>,
    kind: Class,
    shape: Option<Shape>,
    closed: bool,
}

/// The span's end failures (upstream's error.ProfileGpuFailure).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProfileError {
    GpuFailure(String),
}

impl Scope {
    /// The encoder the caller's dispatch encodes into; None on an
    /// inert scope (the caller's own encoder keeps its work).
    pub fn encoder(&self) -> Option<crate::encoder::Encoder<'_>> {
        self.pass.as_ref().map(|p| p.encoder())
    }

    /// Ends the span without counting it (upstream gpu_profile.zig:21
    /// cancel — a buffer that exists but was not closed).
    pub fn cancel(&mut self) {
        if let Some(pass) = &self.pass {
            if !self.closed {
                pass.end();
                self.closed = true;
            }
        }
    }

    /// Closes the pass, commits, waits for the GPU and counts the
    /// span's seconds into its class and shape bucket (upstream
    /// gpu_profile.zig:27 end — a failed buffer reads
    /// error.ProfileGpuFailure).
    pub fn end(&mut self) -> Result<(), ProfileError> {
        let Some(pass) = &self.pass else {
            return Ok(());
        };
        if self.closed {
            return Ok(());
        }
        pass.end();
        self.closed = true;
        pass.cb.commit();
        pass.cb.wait();
        if let Some(problem) = pass.cb.failure() {
            return Err(ProfileError::GpuFailure(problem));
        }
        let seconds = pass.cb.gpu_seconds();
        let mut s = self.state.lock().unwrap();
        s.calls[self.kind.index()] += 1;
        s.seconds[self.kind.index()] += seconds;
        if let Some(shape) = self.shape {
            let mut found: Option<usize> = None;
            for (j, entry) in s.shapes[..s.shape_count].iter().enumerate() {
                if entry.n == shape.n
                    && entry.k == shape.k
                    && entry.sk == shape.sk
                    && entry.bits == shape.bits
                {
                    found = Some(j);
                    break;
                }
            }
            let j = match found {
                Some(j) => Some(j),
                None if s.shape_count < MAX_SHAPES => {
                    let j = s.shape_count;
                    s.shapes[j] = Shape::default();
                    s.shape_count += 1;
                    Some(j)
                }
                None => {
                    s.shapes_overflow = true;
                    None
                }
            };
            if let Some(j) = j {
                s.shapes[j].calls += 1;
                s.shapes[j].gpu_seconds += seconds;
            }
        }
        Ok(())
    }
}

/// The caller-side helper: a trace's scope, or an inert one (upstream
/// gpu_profile.zig:67 begin over a nullable trace).
pub fn begin(trace: Option<&Trace>, kind: Class, shape: Option<Shape>) -> Scope {
    match trace {
        Some(t) => t.begin(kind, shape),
        None => Scope {
            pass: None,
            state: Arc::new(Mutex::new(State::default())),
            kind,
            shape,
            closed: true,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_profiling_keeps_the_caller_encoder_and_records_no_spans() {
        // upstream gpu_profile.zig's test
        let trace = Trace::disabled();
        assert!(!trace.enabled());
        let mut span = begin(Some(&trace), Class::Dense, None);
        span.end().unwrap();
        span.cancel();
        // the inert scope holds no buffer and counted nothing
        assert!(span.pass.is_none());
        let (_, calls, _, _) = trace.snapshot();
        assert_eq!(calls[0], 0);
    }

    #[test]
    fn a_missing_trace_is_inert_like_a_disabled_one() {
        let mut span = begin(None, Class::Copy, None);
        span.end().unwrap();
        span.cancel();
        assert!(span.pass.is_none());
    }
}
