//! Paired same-stream events describe one prompt chunk without serializing
//! its compute and transport streams.
//!
//! Port of the host state machine of `zig/src/families/glm/cuda_prompt_trace.zig`
//! (180 lines): `Stage`, `Site`, `Meta`, `Pair`, `Scope` and `Trace`'s
//! ownership/overlap/refusal rules. CUDA events, streams and the profiler's
//! log lines are behind the safe [`EventClock`] seam; `cuda_prof.zig`'s
//! `Prof` storage/reporting and the live driver calls stay runtime gaps. The
//! capacity formula from `cuda_prof.zig:58` is carried as [`prompt_capacity`].

use std::cell::{Cell, RefCell};

/// The stages one prompt chunk's trace separates.
///
/// Upstream: `cuda_prompt_trace.zig:5  pub const Stage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    ControlReduce,
    TokenGather,
    CacheWrite,
    PromptScore,
    Drafter,
    ReplicatedQakva,
    Projections,
    IndexUpdate,
    IndexScore,
    IndexSelect,
    Mla,
    Kda,
    Ffn,
    Router,
    Experts,
    SharedExpert,
    OutputProjection,
    Glue,
    Partials,
    Glued,
    AllGather,
    WaitFilled,
    WaitGathered,
    WaitGlues,
    WaitShared,
    Embed,
    Head,
    Gate,
    Draw,
    Mtp,
    Commit,
}

/// Which site emitted the span.
///
/// Upstream: `cuda_prompt_trace.zig:37  pub const Site`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Site {
    #[default]
    Chunk,
    Mixer,
    Ffn,
}

/// What chunk the trace covers.
///
/// Upstream: `cuda_prompt_trace.zig:38  pub const Meta`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Meta {
    pub rank: usize,
    pub slot: u32,
    pub start: usize,
    pub rows: usize,
}

/// Why a prompt trace refused.
///
/// Upstream: `cuda_prompt_trace.zig`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceError {
    OutOfDeviceMemory,
    InvalidPromptProfile,
    IncompletePromptProfile,
}

impl std::fmt::Display for TraceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            TraceError::OutOfDeviceMemory => "OutOfDeviceMemory",
            TraceError::InvalidPromptProfile => "InvalidPromptProfile",
            TraceError::IncompletePromptProfile => "IncompletePromptProfile",
        })
    }
}

impl std::error::Error for TraceError {}

/// The host event seam replacing `cuda.Driver`'s event API: a virtual stream
/// clock in tests or the real CUDA events at runtime.
pub trait EventClock {
    type Event: Copy;

    /// Create one timing event (upstream `cuda.Event.init(d, true)`).
    ///
    /// # Errors
    /// Any driver failure, e.g. [`TraceError::OutOfDeviceMemory`].
    fn create(&mut self) -> Result<Self::Event, TraceError>;
    fn destroy(&mut self, event: Self::Event);
    fn record(&mut self, event: Self::Event, stream: usize) -> Result<(), TraceError>;
    fn wait(&mut self, stream: usize, event: Self::Event) -> Result<(), TraceError>;
    fn synchronize(&mut self, event: Self::Event) -> Result<(), TraceError>;
    fn elapsed(&mut self, first: Self::Event, last: Self::Event) -> Result<f32, TraceError>;
}

/// One paired span: the event recorded when it began and when it ended.
///
/// Upstream: `cuda_prompt_trace.zig:39  const Pair`.
#[derive(Clone, Copy, Debug)]
pub struct Pair<E: Copy> {
    pub first: E,
    pub last: E,
    pub stream: usize,
    pub stage: Stage,
    pub layer: Option<usize>,
    pub piece: Option<usize>,
    pub site: Site,
    pub complete: bool,
    pub ms: f32,
}

/// A started span; `end` records its owning-stream event once.
///
/// Upstream: `cuda_prompt_trace.zig:51  pub const Scope`.
pub struct Scope<'a, B: EventClock> {
    trace: Option<&'a Trace<B>>,
    index: usize,
}

impl<B: EventClock> Scope<'_, B> {
    /// The no-trace scope: performs no event record, sync or timing query.
    #[must_use]
    pub fn disabled() -> Scope<'static, B> {
        Scope {
            trace: None,
            index: 0,
        }
    }

    /// Record the span's ending event (or invalidate on failure/double end).
    ///
    /// Upstream: `cuda_prompt_trace.zig:56  pub fn end`.
    pub fn end(&self) {
        if let Some(t) = self.trace {
            t.end_scope(self.index);
        }
    }
}

/// One chunk's paired event storage.
///
/// Upstream: `cuda_prompt_trace.zig:73  pub const Trace`.
pub struct Trace<B: EventClock> {
    clock: RefCell<B>,
    pub events: RefCell<Vec<Pair<B::Event>>>,
    n: Cell<usize>,
    meta: Cell<Meta>,
    layer: Cell<Option<usize>>,
    piece: Cell<Option<usize>>,
    site: Cell<Site>,
    pub(crate) usable: Cell<bool>,
    pub(crate) active: Cell<bool>,
    pub(crate) invalid: Cell<bool>,
}

impl<B: EventClock> Trace<B> {
    /// Allocate `capacity` pairs of timing events, unwinding every event made
    /// if any creation fails.
    ///
    /// Upstream: `cuda_prompt_trace.zig:92  pub fn init`.
    ///
    /// # Errors
    /// The clock's creation failure with all already-created events destroyed.
    pub fn init(mut clock: B, capacity: usize) -> Result<Trace<B>, TraceError> {
        let mut events: Vec<Pair<B::Event>> = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            let first = match clock.create() {
                Ok(e) => e,
                Err(err) => {
                    for p in &events {
                        clock.destroy(p.first);
                        clock.destroy(p.last);
                    }
                    return Err(err);
                }
            };
            let last = match clock.create() {
                Ok(e) => e,
                Err(err) => {
                    clock.destroy(first);
                    for p in &events {
                        clock.destroy(p.first);
                        clock.destroy(p.last);
                    }
                    return Err(err);
                }
            };
            events.push(Pair {
                first,
                last,
                stream: 0,
                stage: Stage::Commit,
                layer: None,
                piece: None,
                site: Site::Chunk,
                complete: false,
                ms: 0.0,
            });
        }
        Ok(Trace {
            clock: RefCell::new(clock),
            events: RefCell::new(events),
            n: Cell::new(0),
            meta: Cell::new(Meta::default()),
            layer: Cell::new(None),
            piece: Cell::new(None),
            site: Cell::new(Site::Chunk),
            usable: Cell::new(true),
            active: Cell::new(false),
            invalid: Cell::new(false),
        })
    }

    fn destroy_events(&self) {
        let mut clock = self.clock.borrow_mut();
        for p in self.events.borrow().iter() {
            clock.destroy(p.first);
            clock.destroy(p.last);
        }
    }

    /// Start a trace for `meta`: reset the span count, flags and site context.
    ///
    /// Upstream: `cuda_prompt_trace.zig:118  pub fn begin`.
    pub fn begin(&self, meta: Meta) {
        self.n.set(0);
        self.invalid.set(false);
        self.active.set(true);
        self.meta.set(meta);
        self.layer.set(None);
        self.piece.set(None);
        self.site.set(Site::Chunk);
    }

    /// Set the context a span captures (upstream's `t.layer = ...; t.site = ...`).
    pub fn set_context(&self, layer: Option<usize>, piece: Option<usize>, site: Site) {
        self.layer.set(layer);
        self.piece.set(piece);
        self.site.set(site);
    }

    /// Open one span on `stream`: records its first event.
    ///
    /// Upstream: `cuda_prompt_trace.zig:127  pub fn span`.
    pub fn span(&self, stream: usize, stage: Stage) -> Scope<'_, B> {
        if !self.active.get() {
            return Scope {
                trace: None,
                index: 0,
            };
        }
        let index = self.n.get();
        if index == self.events.borrow().len() {
            self.invalid.set(true);
            return Scope {
                trace: None,
                index: 0,
            };
        }
        self.n.set(index + 1);
        let first = {
            let mut events = self.events.borrow_mut();
            let p = &mut events[index];
            p.stream = stream;
            p.stage = stage;
            p.layer = self.layer.get();
            p.piece = self.piece.get();
            p.site = self.site.get();
            p.complete = false;
            p.first
        };
        if self.clock.borrow_mut().record(first, stream).is_err() {
            self.invalid.set(true);
            return Scope {
                trace: None,
                index: 0,
            };
        }
        Scope {
            trace: Some(self),
            index,
        }
    }

    fn end_scope(&self, index: usize) {
        let last = {
            let mut events = self.events.borrow_mut();
            let p = &mut events[index];
            if p.complete {
                self.invalid.set(true);
                return;
            }
            p.last
        };
        let stream = self.events.borrow()[index].stream;
        if self.clock.borrow_mut().record(last, stream).is_err() {
            self.invalid.set(true);
            return;
        }
        self.events.borrow_mut()[index].complete = true;
    }

    /// Synchronize every completed span and read its elapsed milliseconds.
    ///
    /// Upstream: `cuda_prompt_trace.zig:147  pub fn collect`.
    ///
    /// # Errors
    /// [`TraceError::InvalidPromptProfile`] or [`TraceError::IncompletePromptProfile`].
    pub fn collect(&self) -> Result<(), TraceError> {
        let n = self.n.get();
        if !self.active.get() || self.invalid.get() || n == 0 {
            return Err(TraceError::InvalidPromptProfile);
        }
        for p in self.events.borrow()[..n].iter() {
            if !p.complete {
                return Err(TraceError::IncompletePromptProfile);
            }
        }
        for p in self.events.borrow()[..n].iter() {
            self.clock.borrow_mut().synchronize(p.last)?;
        }
        for i in 0..n {
            let (first, last) = {
                let ev = self.events.borrow();
                (ev[i].first, ev[i].last)
            };
            let ms = self.clock.borrow_mut().elapsed(first, last)?;
            if !ms.is_finite() || ms < 0.0 {
                return Err(TraceError::InvalidPromptProfile);
            }
            self.events.borrow_mut()[i].ms = ms;
        }
        Ok(())
    }

    /// Record the unclosed spans' ending events and synchronize every span;
    /// mark the trace invalid so its reusable events are safe to record again.
    ///
    /// Upstream: `cuda_prompt_trace.zig:160  pub fn drainIncomplete`.
    ///
    /// # Errors
    /// The clock's record or synchronize failure.
    pub fn drain_incomplete(&self) -> Result<(), TraceError> {
        let n = self.n.get();
        for i in 0..n {
            let (complete, last, stream) = {
                let ev = self.events.borrow();
                (ev[i].complete, ev[i].last, ev[i].stream)
            };
            if !complete {
                self.invalid.set(true);
                self.clock.borrow_mut().record(last, stream)?;
                self.events.borrow_mut()[i].complete = true;
            }
        }
        for p in self.events.borrow()[..n].iter() {
            self.clock.borrow_mut().synchronize(p.last)?;
        }
        Ok(())
    }

    /// Close an active trace: drain unfinished spans if needed, then collect
    /// (logging is the runtime caller's).
    ///
    /// Upstream: `cuda_prompt_trace.zig:171  pub fn finish`.
    pub fn finish(&self) {
        if !self.active.get() {
            return;
        }
        self.active.set(false);
        let n = self.n.get();
        let incomplete = self.events.borrow()[..n].iter().any(|p| !p.complete);
        if (self.invalid.get() || incomplete) && self.drain_incomplete().is_err() {
            self.usable.set(false);
        }
        let _ = self.collect();
    }

    /// Drop every allocated event (upstream `deinit`).
    pub fn deinit(&self) {
        self.destroy_events();
    }

    /// Number of spans opened in the current trace.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n.get()
    }

    /// Whether no span has been opened.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n.get() == 0
    }

    #[must_use]
    pub fn meta(&self) -> Meta {
        self.meta.get()
    }

    /// The prompt-only trace capacity formula from `cuda_prof.zig:58`.
    ///
    /// Upstream: `cuda_prof.zig:58  pub fn promptCapacity`.
    #[must_use]
    pub fn prompt_capacity(layers: usize, pieces: usize) -> usize {
        64 + layers * (64 + 16 * pieces)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[derive(Default)]
    struct Fake {
        count: usize,
        live: usize,
        fail: usize,
        bad_elapsed: bool,
        times: Vec<f32>,
        streams: Vec<usize>,
        clocks: [f32; 3],
        records: usize,
        syncs: usize,
        elapsed_calls: usize,
    }

    impl Fake {
        fn reset() -> Rc<RefCell<Fake>> {
            Rc::new(RefCell::new(Fake {
                times: vec![0.0; 4096],
                streams: vec![0; 4096],
                fail: usize::MAX,
                ..Fake::default()
            }))
        }
    }

    impl EventClock for Rc<RefCell<Fake>> {
        type Event = usize;

        fn create(&mut self) -> Result<usize, TraceError> {
            let mut f = self.borrow_mut();
            if f.count == f.fail {
                return Err(TraceError::OutOfDeviceMemory);
            }
            if f.count + 1 == f.times.len() {
                return Err(TraceError::OutOfDeviceMemory);
            }
            f.count += 1;
            f.live += 1;
            Ok(f.count)
        }
        fn destroy(&mut self, _event: usize) {
            self.borrow_mut().live -= 1;
        }
        fn record(&mut self, event: usize, stream: usize) -> Result<(), TraceError> {
            let mut f = self.borrow_mut();
            f.records += 1;
            f.times[event] = f.clocks[stream];
            f.streams[event] = stream;
            Ok(())
        }
        fn wait(&mut self, stream: usize, event: usize) -> Result<(), TraceError> {
            let mut f = self.borrow_mut();
            f.clocks[stream] = f.clocks[stream].max(f.times[event]);
            Ok(())
        }
        fn synchronize(&mut self, _event: usize) -> Result<(), TraceError> {
            self.borrow_mut().syncs += 1;
            Ok(())
        }
        fn elapsed(&mut self, a: usize, b: usize) -> Result<f32, TraceError> {
            let mut f = self.borrow_mut();
            f.elapsed_calls += 1;
            if f.streams[a] != f.streams[b] {
                return Err(TraceError::InvalidPromptProfile);
            }
            Ok(if f.bad_elapsed {
                f32::NAN
            } else {
                f.times[b] - f.times[a]
            })
        }
    }

    const META: Meta = Meta {
        rank: 1,
        slot: 7,
        start: 2048,
        rows: 2048,
    };

    #[test]
    fn glm_prompt_profile_paired_owning_stream_events_separate_overlapped_work_and_exposed_waits() {
        // upstream cuda_prompt_trace_test.zig:90
        let fake = Fake::reset();
        let p = Trace::init(fake.clone(), 16).unwrap();
        let main = 1usize;
        let side = 2usize;
        p.begin(META);
        p.set_context(Some(3), Some(2), Site::Mixer);
        fake.borrow_mut().clocks[1] = 10.0;
        let projection = p.span(main, Stage::ReplicatedQakva);
        fake.borrow_mut().clocks[1] = 15.0;
        projection.end();
        fake.borrow_mut().clocks[2] = 2.0;
        let filled = p.span(side, Stage::WaitFilled);
        let ev0 = p.events.borrow()[0].last;
        assert!(EventClock::wait(&mut fake.clone(), side, ev0).is_ok());
        filled.end();
        let network = p.span(side, Stage::Partials);
        fake.borrow_mut().clocks[2] = 22.0;
        network.end();
        let gathered = p.span(main, Stage::WaitGathered);
        let ev2 = p.events.borrow()[2].last;
        assert!(EventClock::wait(&mut fake.clone(), main, ev2).is_ok());
        gathered.end();
        let kda = p.span(main, Stage::Kda);
        fake.borrow_mut().clocks[1] = 31.0;
        kda.end();
        let ffn = p.span(main, Stage::Ffn);
        let router = p.span(main, Stage::Router);
        fake.borrow_mut().clocks[1] = 34.0;
        router.end();
        fake.borrow_mut().clocks[1] = 41.0;
        ffn.end();
        p.collect().unwrap();
        let expected = [5.0f32, 13.0, 7.0, 7.0, 9.0, 10.0, 3.0];
        {
            let events = p.events.borrow();
            assert_eq!(p.len(), 7);
            for (pair, ms) in events[..p.len()].iter().zip(expected) {
                assert_eq!(ms, pair.ms);
                assert_eq!(Some(3), pair.layer);
                assert_eq!(Some(2), pair.piece);
                assert_eq!(Site::Mixer, pair.site);
            }
        }
        assert_eq!(META, p.meta());
        {
            let f = fake.borrow();
            assert_eq!(7, f.syncs);
            assert_eq!(14, f.records);
        }
        p.active.set(false);
        let created = fake.borrow().count;
        p.begin(Meta {
            rank: 0,
            slot: 9,
            start: 4096,
            rows: 1,
        });
        let next = p.span(main, Stage::Head);
        next.end();
        p.collect().unwrap();
        assert_eq!(1, p.len());
        assert_eq!(None, p.events.borrow()[0].layer);
        assert_eq!(None, p.events.borrow()[0].piece);
        assert_eq!(created, fake.borrow().count);
        p.deinit();
    }

    #[test]
    fn glm_prompt_profile_disabled_scope_performs_no_allocation_event_record_sync_or_timing_query() {
        // upstream cuda_prompt_trace_test.zig:142
        let fake = Fake::reset();
        let stamp: Scope<'_, Rc<RefCell<Fake>>> = Scope::disabled();
        stamp.end();
        let f = fake.borrow();
        assert_eq!(0, f.count + f.records + f.syncs + f.elapsed_calls);
    }

    #[test]
    fn glm_prompt_profile_event_allocation_failure_unwinds_every_successfully_created_event() {
        // upstream cuda_prompt_trace_test.zig:153
        for fail in 0..8 {
            let fake = Fake::reset();
            fake.borrow_mut().fail = fail;
            let out = Trace::init(fake.clone(), 4);
            assert_eq!(Some(TraceError::OutOfDeviceMemory), out.err());
            assert_eq!(0, fake.borrow().live);
        }
    }

    #[test]
    fn glm_prompt_profile_incomplete_overflow_failed_chunks_and_nonfinite_elapsed_values_refuse() {
        // upstream cuda_prompt_trace_test.zig:164
        let fake = Fake::reset();
        let p = Trace::init(fake.clone(), 1).unwrap();
        p.begin(META);
        let stamp = p.span(1, Stage::IndexScore);
        assert_eq!(Err(TraceError::IncompletePromptProfile), p.collect());
        stamp.end();
        fake.borrow_mut().bad_elapsed = true;
        assert_eq!(Err(TraceError::InvalidPromptProfile), p.collect());
        fake.borrow_mut().bad_elapsed = false;
        p.invalid.set(true);
        assert_eq!(Err(TraceError::InvalidPromptProfile), p.collect());
        p.begin(META);
        let one = p.span(1, Stage::Head);
        one.end();
        let extra = p.span(1, Stage::Head);
        extra.end();
        assert_eq!(Err(TraceError::InvalidPromptProfile), p.collect());
        p.deinit();
    }

    #[test]
    fn glm_prompt_profile_trace_capacity_formula_and_reusable_prompt_storage() {
        // upstream cuda_prompt_trace_test.zig:195 (promptCapacity half; the
        // cuda_prof.Prof startup allocation is a runtime gap)
        let cap = Trace::<Rc<RefCell<Fake>>>::prompt_capacity(45, 3);
        assert_eq!(5104, cap);
        assert_eq!(10208, 2 * cap);
        let fake = Fake::reset();
        let p = Trace::init(fake.clone(), 64).unwrap();
        let created = fake.borrow().count;
        p.begin(META);
        assert_eq!(Err(TraceError::InvalidPromptProfile), p.collect());
        let s = p.span(1, Stage::Head);
        assert_eq!(1, p.len());
        s.end();
        p.active.set(false);
        p.begin(META);
        let next = p.span(1, Stage::Head);
        next.end();
        p.collect().unwrap();
        assert_eq!(created, fake.borrow().count);
        p.deinit();
        assert_eq!(0, fake.borrow().live);
    }

    #[test]
    fn glm_prompt_profile_a_failed_chunk_drains_unfinished_spans_before_its_reusable_events_can_be_recorded_again() {
        // upstream cuda_prompt_trace_test.zig:241
        let fake = Fake::reset();
        let p = Trace::init(fake.clone(), 2).unwrap();
        p.begin(META);
        let _side = p.span(2, Stage::Partials);
        fake.borrow_mut().clocks[2] = 19.0;
        p.drain_incomplete().unwrap();
        assert_eq!(1, fake.borrow().syncs);
        let events = p.events.borrow();
        assert!(events[0].complete);
        drop(events);
        assert!(p.invalid.get());
        assert_eq!(Err(TraceError::InvalidPromptProfile), p.collect());
        p.deinit();
    }
}
