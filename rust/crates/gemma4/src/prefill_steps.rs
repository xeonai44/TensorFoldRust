//! Gemma 4's prompt pass a chunk a call: today's cuts, a chunk a step, marks
//! after the drafter's absorb.
//!
//! Port of `zig/src/families/gemma4/prefill_steps.zig` (50 lines) and its
//! host-testable stepping rule. The Metal `Run` (prompt encode, taps, logits)
//! stays a device-bound gap.

use std::sync::atomic::Ordering;

use tensorfold_lanes::{Error, Stream};

/// A chunk's image span (upstream `prompt.Span` fields the cut reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub at: usize,
    pub n: usize,
}

/// A chunk from `at`: `rows` at most, cut at planned starts and kept marks,
/// never inside an image's span (prefill_steps.zig:7 `chunkEnd`).
#[must_use]
pub fn chunk_end(
    len: usize,
    at: usize,
    rows: usize,
    chunks: &[u32],
    marks: &[u32],
    spans: &[Span],
) -> usize {
    let mut end = len.min(at.saturating_add(rows));
    // planned chunk starts and kept marks cut a chunk (resumed and fresh
    // passes cut alike past them)
    for cuts in [chunks, marks] {
        for &x in cuts {
            let x = x as usize;
            if x > at && x < end {
                end = x;
            }
        }
    }
    // an image's rows see each other on sliding layers: no cut inside one
    // (before it, or past it when it leads)
    for span in spans {
        if span.at < end && span.at + span.n > end {
            end = if span.at > at { span.at } else { span.at + span.n };
        }
    }
    end
}

/// A stream's pass in progress: its next chunk's first row, and a mark kept
/// once its drafter has absorbed the chunk (prefill_steps.zig:21 `Fill`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fill {
    pub at: usize,
    pub mark: Option<u32>,
}

/// One chunk's work (upstream's `r: anytype` with `run` and `keep`).
pub trait Run {
    fn run(&mut self, s: &mut Stream<'_>, at: usize, end: usize) -> Result<(), Error>;
    fn keep(&mut self, s: &mut Stream<'_>, at: u32);
}

/// One chunk of `s` from `f.at` through `r` (`run`, `keep`); `later` keeps
/// marks at the next call. True once all in (prefill_steps.zig:24 `step`).
///
/// # Errors
/// [`Error::Cancelled`] when the stream was cancelled, or the run's refusal.
pub fn step<R: Run>(
    r: &mut R,
    s: &mut Stream<'_>,
    f: &mut Fill,
    rows: usize,
    spans: &[Span],
    later: bool,
) -> Result<bool, Error> {
    if let Some(m) = f.mark {
        // the drafter absorbed the last chunk: the state kept there carries
        // its context
        r.keep(s, m);
    }
    f.mark = None;
    if s.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let len = s.prompt().len();
    let end = chunk_end(len, f.at, rows, s.chunks, s.reuse.marks, spans);
    r.run(s, f.at, end)?;
    s.fill_at.store(end as u32, Ordering::Relaxed);
    f.at = end;
    if s.reuse.marks.contains(&(end as u32)) {
        if later && end < len {
            f.mark = Some(end as u32);
        } else {
            r.keep(s, end as u32);
        }
    }
    Ok(end == len)
}

/// Rows a tap holds: `rows` from `start`, written at generation `gen` (None:
/// current until rewritten by the stream) (prefill_steps.zig:40 `Held`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub start: u64,
    pub rows: usize,
    pub generation: Option<u64>,
}

/// Whether `h` holds `[start, start + count)` and nothing has overwritten it
/// since (its generation is `now`) (prefill_steps.zig:43 `holds`).
#[must_use]
pub fn holds(h: Held, now: u64, start: u64, count: u32) -> bool {
    if let Some(g) = h.generation {
        if g != now {
            return false;
        }
    }
    count > 0
        && start >= h.start
        && start.saturating_add(count as u64) <= h.start.saturating_add(h.rows as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use tensorfold_lanes::stream::{Spec, Stream};

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        Chunk { id: u8, at: usize, end: usize },
        Keep(u32),
    }

    struct Rec<'a> {
        log: &'a mut Vec<Event>,
    }

    impl Run for Rec<'_> {
        fn run(&mut self, s: &mut Stream<'_>, at: usize, end: usize) -> Result<(), Error> {
            self.log.push(Event::Chunk {
                id: s.id.as_bytes()[0],
                at,
                end,
            });
            Ok(())
        }

        fn keep(&mut self, _: &mut Stream<'_>, at: u32) {
            self.log.push(Event::Keep(at));
        }
    }

    /// The cuts of main's whole loop (backend.zig before #3021), copied as
    /// they were: every stepped pass must equal them (prefill_steps_test.zig:13).
    fn main_cuts(
        len: usize,
        from: usize,
        rows: usize,
        chunks: &[u32],
        marks: &[u32],
        spans: &[Span],
    ) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        while at < len {
            let end = chunk_end(len, at, rows, chunks, marks, spans);
            out.push((at, end));
            at = end;
        }
        out
    }

    const PROMPT_LEN: usize = 1300;
    const PLANNED: [u32; 1] = [700];
    const KEPT: [u32; 1] = [900];
    const IMAGES: [Span; 1] = [Span { at: 480, n: 100 }];

    /// Mirrors prefill_steps_test.zig:51 (host half): one call runs one chunk
    /// at today's cut, and the calls' chunks are the whole loop's. The engine
    /// and stepped wrapper walks (prefill_steps_test.zig:170,237) need the
    /// deferred lane stepped pass and stay documented gaps.
    #[test]
    fn gemma_metal_steps_one_call_runs_one_chunk_at_todays_cut_and_the_callss_chunks_are_the_whole_loops()
    {
        let ids: Vec<u32> = (0..PROMPT_LEN).map(|i| (i % 97 + 3) as u32).collect();
        let want = main_cuts(PROMPT_LEN, 0, 512, &PLANNED, &KEPT, &IMAGES);
        assert_eq!(want, vec![(0, 480), (480, 700), (700, 900), (900, 1300)]);
        for later in [false, true] {
            let mut s = Stream::init(Spec {
                chunks: &PLANNED,
                ..Spec::new("s", &ids, 4)
            });
            s.reuse.marks = &KEPT;
            let mut log = Vec::new();
            let mut f = Fill::default();
            for (i, w) in want.iter().enumerate() {
                let before = log.len();
                let done = step(&mut Rec { log: &mut log }, &mut s, &mut f, 512, &IMAGES, later).unwrap();
                assert_eq!(i + 1 == want.len(), done);
                let ran = log[before..]
                    .iter()
                    .find_map(|e| match e {
                        Event::Chunk { id, at, end } => Some((*id, *at, *end)),
                        Event::Keep(_) => None,
                    })
                    .expect("a chunk ran");
                assert_eq!(ran, (b's', w.0, w.1));
                assert_eq!(
                    1,
                    log[before..]
                        .iter()
                        .filter(|e| matches!(e, Event::Chunk { .. }))
                        .count()
                );
                assert_eq!(w.1 as u32, s.fill_at.load(Ordering::Relaxed));
            }
            assert_eq!(5, log.len());
            assert_eq!(Event::Keep(900), log[3]);
        }
        // a resumed pass from the planned start at 700 cuts as the whole loop
        // does from there
        let resumed = main_cuts(PROMPT_LEN, 700, 512, &PLANNED, &KEPT, &IMAGES);
        let mut s = Stream::init(Spec {
            chunks: &PLANNED,
            ..Spec::new("s", &ids, 4)
        });
        s.reuse.marks = &KEPT;
        let mut log = Vec::new();
        let mut f = Fill { at: 700, mark: None };
        while !step(&mut Rec { log: &mut log }, &mut s, &mut f, 512, &IMAGES, false).unwrap() {}
        let got: Vec<(usize, usize)> = log
            .iter()
            .filter_map(|e| match e {
                Event::Chunk { at, end, .. } => Some((*at, *end)),
                Event::Keep(_) => None,
            })
            .collect();
        assert_eq!(resumed, got);
    }

    /// Port-added: a cancelled stream stops before its chunk runs.
    #[test]
    fn port_added_a_cancelled_stream_stops_before_its_chunk_runs() {
        use std::cell::Cell;
        use std::rc::Rc;
        struct Cancel(Rc<Cell<bool>>);
        impl tensorfold_lanes::stream::CancelCheck for Cancel {
            fn is_cancelled(&mut self) -> bool {
                self.0.get()
            }
        }
        let flag = Rc::new(Cell::new(true));
        let ids = [1u32, 2, 3];
        let mut s = Stream::init(Spec {
            cancel_check: Some(Box::new(Cancel(flag))),
            ..Spec::new("c", &ids, 1)
        });
        let mut log = Vec::new();
        let mut f = Fill::default();
        assert_eq!(
            step(&mut Rec { log: &mut log }, &mut s, &mut f, 4, &[], false).err(),
            Some(Error::Cancelled)
        );
        assert!(log.is_empty());
        let _ = VecDeque::<u32>::new();
    }

    /// Port-added: a tap's held range and generation follow `holds`.
    #[test]
    fn port_added_a_taps_held_range_and_generation_follow_holds() {
        let h = Held {
            start: 10,
            rows: 5,
            generation: Some(7),
        };
        assert!(holds(h, 7, 10, 1));
        assert!(holds(h, 7, 13, 2));
        assert!(!holds(h, 7, 14, 2));
        assert!(!holds(h, 7, 9, 1));
        assert!(!holds(h, 8, 10, 1));
        assert!(!holds(h, 7, 10, 0));
        let current = Held {
            generation: None,
            ..h
        };
        assert!(holds(current, 99, 10, 5));
    }

    // ---- The two remaining upstream walks (prefill_steps_test.zig:170, :237):
    // the lanes engine steps Gemma's backend a chunk a call, another stream
    // decodes between chunks, and a Drafted wrapper feeds a drafter each
    // chunk's tapped rows. Adapted from the same host harness as MiniMax-M3's
    // `prefill_steps.rs` tests: the recording backend lives in shared
    // Rc<RefCell<_>>/Rc<Cell<_>> handles because Rust's safe Engine holds the
    // backend mutably (upstream's `Gem.current` static aliases it).

    use std::cell::{Cell as StdCell, RefCell};
    use std::collections::HashMap;
    use std::rc::Rc;
    use tensorfold_lanes::backend::{
        Backend, Dtype, Features, Feed, Space, Verified, Window,
    };
    use tensorfold_lanes::config::Cost;
    use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
    use tensorfold_lanes::fake::Fake;
    use tensorfold_lanes::stream::Reuse;
    use tensorfold_lanes::{Config, FixedClock};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum HostEvent {
        Chunk { id: u8, at: usize, end: usize },
        Keep(u32),
        Decode(u8),
        Absorb { start: u64, rows: u32 },
    }

    /// The lanes fake with Gemma's stepping in front: its prompt passes a
    /// chunk a call at `rows` (4 here), logged.
    /// Upstream: `prefill_steps_test.zig:96  const Gem`.
    struct Gem {
        fake: Fake,
        fills: HashMap<usize, Fill>,
        log: Rc<RefCell<Vec<HostEvent>>>,
        held: Rc<RefCell<HashMap<usize, Held>>>,
        prompt_gen: Rc<StdCell<u64>>,
        prefills: Rc<StdCell<usize>>,
    }

    const GEM_ROWS: usize = 4;

    impl Gem {
        fn new(log: Rc<RefCell<Vec<HostEvent>>>, prefills: Rc<StdCell<usize>>) -> Self {
            Gem {
                fake: Fake::new(),
                fills: HashMap::new(),
                log,
                held: Rc::new(RefCell::new(HashMap::new())),
                prompt_gen: Rc::new(StdCell::new(0)),
                prefills,
            }
        }
    }

    struct GemRun<'a> {
        log: &'a Rc<RefCell<Vec<HostEvent>>>,
        held: &'a Rc<RefCell<HashMap<usize, Held>>>,
        prompt_gen: &'a Rc<StdCell<u64>>,
    }

    impl Run for GemRun<'_> {
        fn run(
            &mut self,
            s: &mut Stream<'_>,
            at: usize,
            end: usize,
        ) -> Result<(), Error> {
            let generation = Some(self.prompt_gen.get() + 1);
            self.prompt_gen.set(self.prompt_gen.get() + 1);
            self.held.borrow_mut().insert(
                s as *mut Stream<'_> as usize,
                Held {
                    start: at as u64,
                    rows: end - at,
                    generation,
                },
            );
            self.log.borrow_mut().push(HostEvent::Chunk {
                id: s.id.as_bytes()[0],
                at,
                end,
            });
            Ok(())
        }

        fn keep(&mut self, _s: &mut Stream<'_>, at: u32) {
            self.log.borrow_mut().push(HostEvent::Keep(at));
        }
    }

    impl Backend for Gem {
        fn prefill_step(
            &mut self,
            s: *mut Stream<'_>,
            _max_rows: u32,
        ) -> Result<Option<bool>, Error> {
            // Safety: the engine's live boxed stream, under lanes' invariants.
            let stream = unsafe { &mut *s };
            let key = s as usize;
            let mut fill = self
                .fills
                .get(&key)
                .copied()
                .unwrap_or(Fill { at: 0, mark: None });
            let drafts = stream.drafts;
            let log = Rc::clone(&self.log);
            let held = Rc::clone(&self.held);
            let prompt_gen = Rc::clone(&self.prompt_gen);
            let done = {
                let mut run = GemRun {
                    log: &log,
                    held: &held,
                    prompt_gen: &prompt_gen,
                };
                step(&mut run, stream, &mut fill, GEM_ROWS, &[], drafts)?
            };
            if done {
                self.fills.remove(&key);
                self.fake.prefill(s)?; // the fake's own state: its tokens follow the whole prompt
                self.prefills.set(self.prefills.get() + 1);
                return Ok(Some(false));
            }
            self.fills.insert(key, fill);
            Ok(Some(true))
        }

        fn reports_fill(&self) -> bool {
            true
        }

        fn has_fill_step(&self) -> bool {
            true
        }

        fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
            self.fake.prefill(s)
        }

        fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
            self.fake.first(s, position)
        }

        fn first_masked(
            &mut self,
            s: *mut Stream<'_>,
            position: u64,
            mask: &[u32],
        ) -> Result<u64, Error> {
            self.fake.first_masked(s, position, mask)
        }

        fn queue(
            &mut self,
            s: *mut Stream<'_>,
            feed: Feed,
            position: u64,
        ) -> Result<u64, Error> {
            self.prompt_gen.set(self.prompt_gen.get() + 1);
            // Safety: the engine's live stream pointer under lanes' invariants.
            let id = unsafe { (*s).id.as_bytes()[0] };
            self.log.borrow_mut().push(HostEvent::Decode(id));
            self.fake.queue(s, feed, position)
        }

        fn read(&mut self, handle: u64) -> Result<u32, Error> {
            self.fake.read(handle)
        }

        fn verify(
            &mut self,
            windows: &[Window<'_>],
            out: &mut [Verified<'_>],
        ) -> Result<(), Error> {
            self.prompt_gen.set(self.prompt_gen.get() + 1);
            for w in windows {
                // Safety: the window's live stream pointer under lanes' invariants.
                let id = unsafe { (*w.stream).id.as_bytes()[0] };
                self.log.borrow_mut().push(HostEvent::Decode(id));
            }
            self.fake.verify(windows, out)
        }

        fn keep(
            &mut self,
            windows: &[Window<'_>],
            paths: &[&[u32]],
        ) -> Result<(), Error> {
            self.fake.keep(windows, paths)
        }

        fn draft(
            &mut self,
            requests: &[tensorfold_lanes::backend::DraftRequest<'_, '_>],
        ) -> Result<(), Error> {
            self.fake.draft(requests)
        }

        fn release(&mut self, s: *mut Stream<'_>) {
            self.fake.release(s)
        }

        fn prepare_features(&mut self, _taps: &[u32]) -> Result<(), Error> {
            Ok(())
        }

        fn has_features(&self) -> bool {
            true
        }

        /// `featuresFn`'s rule: the latest chunk's rows, while no later chunk
        /// has rewritten the scratch.
        fn features(
            &mut self,
            s: *mut Stream<'_>,
            _taps: &[u32],
            start: u64,
            count: u32,
        ) -> Result<Features, Error> {
            let h = *self
                .held
                .borrow()
                .get(&(s as usize))
                .ok_or_else(|| Error::Backend("GemmaTapsNotHeld".into()))?;
            if !holds(h, self.prompt_gen.get(), start, count) {
                return Err(Error::Backend("GemmaTapsNotHeld".into()));
            }
            Ok(Features {
                space: Space::Host,
                dtype: Dtype::Bf16,
                buffer: h.start,
                offset: 0,
                rows: count,
                row_bytes: 2,
                device: 0,
                ready: None,
                normalized: None,
            })
        }

        fn has_first_masked(&self) -> bool {
            self.fake.has_first_masked()
        }
    }

    /// Mirrors `prefill_steps_test.zig:170`: another stream decodes between
    /// two chunks of a long prompt.
    #[test]
    fn another_stream_decodes_between_two_chunks_of_a_long_prompt() {
        let mut costs = [Cost { width: 0, ms: 0.0 }; 16];
        for (i, c) in costs.iter_mut().enumerate().skip(1) {
            c.width = i as u32;
            c.ms = 5.0 + 0.8 * i as f64;
        }
        let model = tensorfold_lanes::config::Model {
            exact_width: 16,
            gpu_tokens: true,
            window_costs: &costs,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 8,
            ..tensorfold_lanes::config::Model::default()
        };
        let cfg = Config::new(&model, 16, 15).expect("the test config");
        let log = Rc::new(RefCell::new(Vec::new()));
        let prefills = Rc::new(StdCell::new(0));
        let mut gem = Gem::new(Rc::clone(&log), Rc::clone(&prefills));
        let held = Rc::clone(&gem.held);
        let prompt_gen = Rc::clone(&gem.prompt_gen);
        let mut clock = FixedClock::default();
        let short = [5u32, 6, 7];
        let long = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut a = Stream::init({
            let mut spec = Spec::new("a", &short, 20);
            spec.drafts = false;
            spec
        });
        let mut b = Stream::init({
            let mut spec = Spec::new("b", &long, 4);
            spec.drafts = false;
            spec
        });
        let mut engine = tensorfold_lanes::Engine::init(&cfg, &mut gem, &mut clock);
        assert!(engine.fills()); // the lane host steps this backend's prompts
        {
            let a_ptr: *mut Stream<'_> = &mut a;
            // Safety: `a` is a live stream held in place for the test;
            // upstream's loop re-reads the fake's prefill count each turn.
            while !unsafe { engine.fill_stream(a_ptr, prefills.get() == 0, 0) }
                .expect("fill a")
            {}
        }
        let b_ptr: *mut Stream<'_> = &mut b;
        let mut first = true;
        // Safety: `b` stays live and unmoved through this loop.
        while !unsafe { engine.fill_stream(b_ptr, first, 0) }.expect("fill b") {
            first = false;
            engine.step().expect("stream a's round between b's chunks");
        }
        while engine.active_count() > 0 {
            engine.step().expect("drain");
        }
        // b's three chunks, each followed by a's decode before the next
        let mut seen: Vec<usize> = Vec::new();
        {
            let events = log.borrow();
            for (i, e) in events.iter().enumerate() {
                if let HostEvent::Chunk { id: b'b', .. } = *e {
                    seen.push(i);
                }
            }
            assert_eq!(seen.len(), 3);
            for pair in seen.windows(2) {
                let between = events[pair[0]..pair[1]]
                    .iter()
                    .any(|e| matches!(*e, HostEvent::Decode(b'a')));
                assert!(between);
            }
        }
        // the decodes since rewrote the scratch: b's last chunk's rows are no
        // longer served (featuresFn's gen rule)
        assert!(!holds(
            held.borrow()[&(b_ptr as usize)],
            prompt_gen.get(),
            8,
            4
        ));
    }

    /// A drafter that records the rows it absorbs and the chunk each came
    /// from (`Features.buffer`: the chunk's start).
    /// Upstream: `prefill_steps_test.zig:198  const Head`.
    struct AbsorbHead {
        log: Rc<RefCell<Vec<HostEvent>>>,
    }

    impl Drafter for AbsorbHead {
        fn taps(&self) -> &[u32] {
            &[3, 7]
        }

        fn facts(&self) -> Facts<'_> {
            Facts {
                depth: 2,
                step_ms: 0.5,
                ..Facts::default()
            }
        }

        fn open(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
            Ok(())
        }

        fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
            for it in items {
                // the rows came from the chunk that starts there
                assert_eq!(it.start, it.features.buffer);
                self.log.borrow_mut().push(HostEvent::Absorb {
                    start: it.start,
                    rows: it.features.rows,
                });
            }
            Ok(())
        }

        fn hold_legacy(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), Error> {
            Ok(())
        }

        fn held(
            &mut self,
            _streams: &[*mut Stream<'_>],
            out: &mut [&mut [u32]],
        ) -> Result<(), Error> {
            for o in out {
                o.fill(0);
            }
            Ok(())
        }

        fn release(&mut self, _s: *mut Stream<'_>) {}
    }

    /// Mirrors `prefill_steps_test.zig:237`: a drafter absorbs every chunk's
    /// tapped rows, and a mark keeps after its chunk's absorb.
    #[test]
    fn a_drafter_absorbs_every_chunks_tapped_rows_and_a_mark_keeps_after_its_chunks_absorb() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let prefills = Rc::new(StdCell::new(0));
        let gem = Gem::new(Rc::clone(&log), prefills);
        let head = AbsorbHead {
            log: Rc::clone(&log),
        };
        let mut wrapped = tensorfold_lanes::drafted::Drafted::init(Box::new(gem), Box::new(head))
            .expect("init");
        // the wrapper steps: the target steps, reports fill, serves taps
        assert!(wrapped.has_fill_step());
        assert!(wrapped.reports_fill());
        let long = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let marks = [8u32];
        let mut s = Stream::init({
            let mut spec = Spec::new("d", &long, 4);
            spec.reuse = Reuse {
                marks: &marks,
                ..Reuse::default()
            };
            spec
        });
        let sp: *mut Stream<'_> = &mut s;
        loop {
            match wrapped.prefill_step(sp, 0).expect("the stepped pass") {
                Some(true) => {}
                Some(false) => break,
                None => panic!("the wrapper lost its stepped pass"),
            }
        }
        wrapped.release(sp);
        let want = [
            HostEvent::Chunk {
                id: b'd',
                at: 0,
                end: 4,
            },
            HostEvent::Absorb { start: 0, rows: 4 },
            HostEvent::Chunk {
                id: b'd',
                at: 4,
                end: 8,
            },
            HostEvent::Absorb { start: 4, rows: 4 },
            HostEvent::Keep(8), // the state at 8 is kept once the drafter holds rows 4..8: its context comes with it
            HostEvent::Chunk {
                id: b'd',
                at: 8,
                end: 12,
            },
            HostEvent::Absorb { start: 8, rows: 3 }, // the last: later
        ];
        let got = log.borrow();
        assert_eq!(got.len(), want.len());
        for (w, g) in want.iter().zip(got.iter()) {
            assert_eq!(w, g);
        }
    }
}
