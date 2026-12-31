//! Chunk-boundary cancellation, background yield and completed prompt progress.
//!
//! Port of `zig/src/families/lfm3/prefill_control.zig` (20 lines): the four
//! helpers `prefill_steps.zig` and the LFM3 Metal backend share.

use tensorfold_lanes::{Error, Stream};

/// Refuse a cancelled stream before its next chunk, keeping the completed rows.
/// Upstream: `prefill_control.zig:2  pub fn cancelled`.
///
/// # Errors
/// [`Error::Cancelled`] when the request was cancelled between chunks.
pub fn cancelled(stream: &mut Stream<'_>, at: usize) -> Result<(), Error> {
    if stream.is_cancelled() {
        stream.keep_interrupted_prefill(at as u32);
        return Err(Error::Cancelled);
    }
    Ok(())
}

/// Refuse a cancelled stream, or a background pass yielding at a chunk start;
/// either way the completed prefix is kept.
/// Upstream: `prefill_control.zig:8  pub fn before`.
///
/// # Errors
/// [`Error::Cancelled`] or [`Error::Yielded`].
pub fn before(stream: &mut Stream<'_>, at: usize) -> Result<(), Error> {
    cancelled(stream, at)?;
    if stream.yields() {
        stream.keep_interrupted_prefill(at as u32);
        return Err(Error::Yielded);
    }
    Ok(())
}

/// Record completed prompt rows in `fill_at`.
/// Upstream: `prefill_control.zig:15  pub fn completed`.
pub fn completed(stream: &Stream<'_>, at: usize) {
    stream
        .fill_at
        .store(at as u32, std::sync::atomic::Ordering::Relaxed);
}

/// Refuse a stream cancelled before its pass finishes.
/// Upstream: `prefill_control.zig:18  pub fn finished`.
///
/// # Errors
/// [`Error::Cancelled`].
pub fn finished(stream: &mut Stream<'_>) -> Result<(), Error> {
    if stream.is_cancelled() {
        return Err(Error::Cancelled);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::atomic::Ordering;

    use tensorfold_lanes::stream::{CancelCheck, MarkHook, Reuse, Spec};

    use super::*;

    /// Upstream `lfm3_prefill_tests.zig:4`'s `Probe`: a scripted cancel/yield
    /// threshold over the stream's completed rows, plus the reuse hook's kept
    /// marks. The Zig probe holds a raw stream pointer; this port shares the
    /// completed row through `Rc<RefCell<_>>` (the test's `completed` wrapper
    /// mirrors `fill_at` into it).
    #[derive(Default)]
    struct Probe {
        cancel_at: Option<u32>,
        yield_at: Option<u32>,
        cancel_checks: usize,
        yield_checks: usize,
        marks: [u32; 4],
        marked: usize,
        fill: u32,
    }

    type Shared = Rc<RefCell<Probe>>;

    struct CancelHook {
        probe: Shared,
    }

    impl CancelCheck for CancelHook {
        fn is_cancelled(&mut self) -> bool {
            let mut p = self.probe.borrow_mut();
            p.cancel_checks += 1;
            match p.cancel_at {
                Some(at) => p.fill >= at,
                None => false,
            }
        }
    }

    struct YieldHook {
        probe: Shared,
    }

    impl CancelCheck for YieldHook {
        fn is_cancelled(&mut self) -> bool {
            let mut p = self.probe.borrow_mut();
            p.yield_checks += 1;
            match p.yield_at {
                Some(at) => p.fill >= at,
                None => false,
            }
        }
    }

    /// Upstream `lfm3_prefill_tests.zig:23`'s `make`.
    fn make<'a>(probe: &Shared, prompt: &'a [u32]) -> Stream<'a> {
        let mut spec = Spec::new("prefill-control", prompt, 1);
        spec.cancel_check = Some(Box::new(CancelHook {
            probe: probe.clone(),
        }));
        spec.yield_check = Some(Box::new(YieldHook {
            probe: probe.clone(),
        }));
        let marked = probe.clone();
        spec.reuse = Reuse {
            hook: Some(MarkHook::new(move |_s: *mut Stream<'_>, row: u32| {
                let mut p = marked.borrow_mut();
                let at = p.marked;
                p.marks[at] = row;
                p.marked += 1;
            })),
            ..Reuse::default()
        };
        Stream::init(spec)
    }

    /// `completed` writes `fill_at`; the mirrored value lets the probe's
    /// cancel/yield hooks read it without a raw stream pointer.
    fn completed_at(probe: &Shared, stream: &Stream<'_>, at: usize) {
        completed(stream, at);
        probe.borrow_mut().fill = at as u32;
    }

    /// Mirrors `lfm3_prefill_tests.zig:34` "LFM3 prefill cancellation takes
    /// priority and no empty prefix is kept".
    #[test]
    fn lfm3_prefill_cancellation_takes_priority_and_no_empty_prefix_is_kept() {
        let probe: Shared = Rc::new(RefCell::new(Probe {
            cancel_at: Some(0),
            yield_at: Some(0),
            ..Probe::default()
        }));
        let ids = [1u32, 2, 3];
        let mut s = make(&probe, &ids);
        assert_eq!(Err(Error::Cancelled), before(&mut s, 0));
        let p = probe.borrow();
        assert_eq!(p.cancel_checks, 1);
        assert_eq!(p.yield_checks, 0);
        assert_eq!(p.marked, 0);
    }

    /// Mirrors `lfm3_prefill_tests.zig:45` "LFM3 stepped prefill checks
    /// cancellation without asking to yield".
    #[test]
    fn lfm3_stepped_prefill_checks_cancellation_without_asking_to_yield() {
        let probe: Shared = Rc::new(RefCell::new(Probe {
            yield_at: Some(0),
            ..Probe::default()
        }));
        let ids = [1u32, 2, 3];
        let mut s = make(&probe, &ids);
        cancelled(&mut s, 0).unwrap();
        assert_eq!(probe.borrow().yield_checks, 0);
        probe.borrow_mut().cancel_at = Some(0);
        assert_eq!(Err(Error::Cancelled), cancelled(&mut s, 0));
        assert_eq!(probe.borrow().yield_checks, 0);
    }

    /// Mirrors `lfm3_prefill_tests.zig:56` "LFM3 prefill background yield
    /// remains distinct from cancellation".
    #[test]
    fn lfm3_prefill_background_yield_remains_distinct_from_cancellation() {
        let probe: Shared = Rc::new(RefCell::new(Probe {
            yield_at: Some(0),
            ..Probe::default()
        }));
        let ids = [1u32, 2, 3];
        let mut s = make(&probe, &ids);
        assert_eq!(Err(Error::Yielded), before(&mut s, 0));
        let p = probe.borrow();
        assert_eq!(p.cancel_checks, 1);
        assert_eq!(p.yield_checks, 1);
    }

    /// Mirrors `lfm3_prefill_tests.zig:65` "LFM3 prefill interruption keeps
    /// only a newly completed partial prefix".
    #[test]
    fn lfm3_prefill_interruption_keeps_only_a_newly_completed_partial_prefix() {
        let probe: Shared = Rc::new(RefCell::new(Probe {
            cancel_at: Some(128),
            ..Probe::default()
        }));
        let ids = [1u32; 300];
        let mut s = make(&probe, &ids);
        completed_at(&probe, &s, 128);
        assert_eq!(Err(Error::Cancelled), before(&mut s, 128));
        assert_eq!(probe.borrow().marks[0], 128);
        s.cached = 128;
        assert_eq!(Err(Error::Cancelled), before(&mut s, 128));
        completed_at(&probe, &s, 300);
        assert_eq!(Err(Error::Cancelled), before(&mut s, 300));
        assert_eq!(probe.borrow().marked, 1);
    }

    /// Mirrors `lfm3_prefill_tests.zig:74` "LFM3 prefill restored and
    /// completed positions publish before callbacks".
    #[test]
    fn lfm3_prefill_restored_and_completed_positions_publish_before_callbacks() {
        let probe: Shared = Rc::new(RefCell::new(Probe {
            yield_at: Some(256),
            ..Probe::default()
        }));
        let ids = [1u32; 300];
        let mut s = make(&probe, &ids);
        s.cached = 128;
        completed_at(&probe, &s, 128);
        before(&mut s, 128).unwrap();
        assert_eq!(s.fill_at.load(Ordering::Relaxed), 128);
        completed_at(&probe, &s, 256);
        assert_eq!(Err(Error::Yielded), before(&mut s, 256));
        let p = probe.borrow();
        assert_eq!(p.marks[0], 256);
        assert_eq!(p.cancel_checks, 2);
        assert_eq!(p.yield_checks, 2);
    }

    /// Mirrors `lfm3_prefill_tests.zig:94` "LFM3 prefill completed background
    /// work ignores yield but honors final cancellation".
    #[test]
    fn lfm3_prefill_completed_background_work_ignores_yield_but_honors_final_cancellation() {
        let probe: Shared = Rc::new(RefCell::new(Probe {
            yield_at: Some(3),
            ..Probe::default()
        }));
        let ids = [1u32, 2, 3];
        let mut s = make(&probe, &ids);
        completed_at(&probe, &s, 3);
        finished(&mut s).unwrap();
        assert_eq!(probe.borrow().yield_checks, 0);
        probe.borrow_mut().cancel_at = Some(3);
        assert_eq!(Err(Error::Cancelled), finished(&mut s));
        let p = probe.borrow();
        assert_eq!(p.yield_checks, 0);
        assert_eq!(p.marked, 0);
    }
}
