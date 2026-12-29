//! Enabled-only numeric frame receipts join actual CUDA forward buckets to the
//! shared core's accepted paths.
//!
//! Port of `zig/src/families/qwen3_5/cuda_round_timing.zig` (45 lines).
//! Labelled adaptation: Rust's lane `Backend` trait does not yet carry
//! upstream's `round_observer` slot, so [`Trace::observer`] returns a safe
//! borrowing [`Observer`] whose [`Observer::done`] emits the same TF_TIMING
//! lines and resets the trace; no raw pointer is cast.

use tensorfold_core::environment_read;

use crate::cuda_mtp_memory::MAX_SEGS;

/// Upstream: `cuda_round_timing.zig:5  pub const Shape`.
pub use crate::cuda_shapes::Shape;

/// Upstream: `cuda_round_timing.zig:12` `TF_TIMING`.
pub const SWITCH_NAME: &str = "TF_TIMING";

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Frame {
    first: usize,
    windows: usize,
    offered: usize,
    bucket: usize,
    ms: f64,
}

/// Upstream: `cuda_round_timing.zig:6  pub const Trace`.
pub struct Trace {
    frames: [Frame; MAX_SEGS],
    len: usize,
}

impl Default for Trace {
    fn default() -> Trace {
        Trace {
            frames: [Frame::default(); MAX_SEGS],
            len: 0,
        }
    }
}

impl Trace {
    /// Whether `TF_TIMING` is on (unset or malformed: off).
    ///
    /// Upstream: `cuda_round_timing.zig:11  pub fn enabled`.
    #[must_use]
    pub fn enabled() -> bool {
        environment_read::read::<bool>(SWITCH_NAME, false).unwrap_or(false)
    }

    /// Allocates a trace only when `on` is set.
    ///
    /// Upstream: `cuda_round_timing.zig:15  pub fn create`.
    #[must_use]
    pub fn create(on: bool) -> Option<Trace> {
        on.then(Trace::default)
    }

    /// An observer of verify rounds that prints the trace's frames.
    ///
    /// Upstream: `cuda_round_timing.zig:22  pub fn observer`.
    #[must_use]
    pub fn observer(&mut self) -> Observer<'_> {
        Observer { trace: self }
    }

    /// Clears the recorded frames.
    ///
    /// Upstream: `cuda_round_timing.zig:26  pub fn reset`.
    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Records one forward frame.
    ///
    /// Upstream: `cuda_round_timing.zig:30  pub fn frame`.
    ///
    /// # Panics
    /// When more than `MAX_SEGS` frames are recorded (upstream's
    /// `std.debug.assert(t.len < t.frames.len)`).
    pub fn frame(&mut self, first: usize, windows: usize, offered: usize, bucket: usize, ms: f64) {
        assert!(self.len < self.frames.len(), "round timing frame overflow");
        self.frames[self.len] = Frame {
            first,
            windows,
            offered,
            bucket,
            ms,
        };
        self.len += 1;
    }

    /// The `[timing] verify_round` lines for `paths`, one per recorded frame.
    #[must_use]
    pub fn lines(&self, paths: &[&[u32]]) -> String {
        let mut out = String::new();
        for frame in &self.frames[..self.len] {
            let mut kept = 0usize;
            for path in &paths[frame.first..][..frame.windows] {
                kept += path.len();
            }
            out.push_str(&format!(
                "[timing] verify_round offered={} kept={} bucket={} ms={:.3}\n",
                frame.offered, kept, frame.bucket, frame.ms
            ));
        }
        out
    }
}

/// A safe borrowing form of upstream's `be.RoundObserver`.
pub struct Observer<'a> {
    trace: &'a mut Trace,
}

impl Observer<'_> {
    /// Emits the recorded frames' TF_TIMING lines and resets the trace.
    ///
    /// Upstream: `cuda_round_timing.zig:36  fn done`.
    pub fn done(&mut self, paths: &[&[u32]]) {
        let text = self.trace.lines(paths);
        eprint!("{text}");
        self.trace.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no inline walk; the port pins `create`, frame order, the
    /// kept-row sum over each window slice, the line format and `reset`.
    #[test]
    fn port_added_trace_create_frames_lines_and_reset() {
        assert!(Trace::create(false).is_none());
        let mut trace = Trace::create(true).expect("trace");
        let a = [1u32, 2, 3];
        let b = [4u32, 5];
        let c = [6u32];
        trace.frame(0, 2, 7, 16, 1.25);
        trace.frame(2, 1, 3, 8, 0.5);
        assert_eq!(
            "[timing] verify_round offered=7 kept=5 bucket=16 ms=1.250\n\
             [timing] verify_round offered=3 kept=1 bucket=8 ms=0.500\n",
            trace.lines(&[&a, &b, &c])
        );
        {
            let mut observer = trace.observer();
            observer.done(&[&a, &b, &c]);
        }
        assert_eq!("", trace.lines(&[&a, &b, &c]));
        // After reset the trace accepts fresh frames.
        trace.frame(1, 1, 2, 8, 2.0);
        assert_eq!(
            "[timing] verify_round offered=2 kept=2 bucket=8 ms=2.000\n",
            trace.lines(&[&a, &b, &c])
        );
        // The live TF_TIMING row is read without mutating the environment.
        let _ = Trace::enabled();
    }
}
