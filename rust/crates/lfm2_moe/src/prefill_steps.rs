//! Stepped prompt chunks: a chunk a call cut at planned starts and kept marks,
//! the tap-hold window rule and the stepped pass loop.
//!
//! Port of `zig/src/families/lfm2_moe/prefill_steps.zig` (`chunkEnd`, `Fill`,
//! `step`, `cancel`, `Held`, `holds`) and all four host walks of
//! `prefill_steps_test.zig` over `lanes::Stream`, the lane engine fake and the
//! drafted wrapper. The Metal `Run` (prompt encode, taps, logits) stays a
//! device-bound gap.

use std::sync::atomic::Ordering;

use tensorfold_lanes::{Error, Stream};

/// A chunk from `at`: `rows` at most, cut at the next planned chunk start and
/// the next kept mark (main's loop body).
///
/// Upstream: `prefill_steps.zig:7  pub fn chunkEnd`.
#[must_use]
pub fn chunk_end(len: usize, at: usize, rows: usize, chunks: &[u32], marks: &[u32]) -> usize {
    let mut end = len.min(at + rows);
    for &boundary in chunks {
        let boundary = boundary as usize;
        if boundary > at {
            end = end.min(boundary);
            break;
        }
    }
    // main carried `mark` across chunks; it only skips marks at or before `at`,
    // so a fresh scan stops there too
    let mut mark = 0usize;
    while mark < marks.len() && marks[mark] as usize <= at {
        mark += 1;
    }
    if mark < marks.len() {
        end = end.min(marks[mark] as usize);
    }
    end
}

/// A stream's pass in progress: its next chunk's first row, and a mark kept once
/// its drafter has absorbed the chunk.
///
/// Upstream: `prefill_steps.zig:21  pub const Fill`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fill {
    pub at: usize,
    pub mark: Option<u32>,
}

/// What `step` drives on a backend: one chunk's forward and one kept mark.
/// Upstream: `prefill_steps.zig:24  fn step`'s `r` (`run`, `keep`).
pub trait Runner {
    /// Run the chunk `[at, end)`.
    ///
    /// # Errors
    /// The backend's refusal.
    fn run(&mut self, s: &mut Stream<'_>, at: usize, end: usize) -> Result<(), Error>;

    /// Keep the prompt state through `at` tokens.
    fn keep(&mut self, s: &mut Stream<'_>, at: u32);
}

/// One chunk of `s` from `f.at` through `r` (`run`, `keep`); `later` keeps
/// marks at the next call. True once all in.
///
/// Upstream: `prefill_steps.zig:24  pub fn step`.
///
/// # Errors
/// [`Error::Cancelled`] when the stream was cancelled, or the runner's refusal.
pub fn step<R: Runner>(
    r: &mut R,
    s: &mut Stream<'_>,
    f: &mut Fill,
    rows: usize,
    later: bool,
) -> Result<bool, Error> {
    if let Some(m) = f.mark {
        // the drafter absorbed the last chunk: the state kept there carries its context
        r.keep(s, m);
    }
    f.mark = None;
    if s.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let len = s.prompt().len();
    let end = chunk_end(len, f.at, rows, s.chunks, s.reuse.marks);
    r.run(s, f.at, end)?;
    // the forward waits on its command buffer: these rows are in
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

/// The host cancels between chunks: the state at the pass's last chunk end is
/// kept (no prompt work runs).
///
/// Upstream: `prefill_steps.zig:40  pub fn cancel`.
pub fn cancel(s: &mut Stream<'_>, f: Option<Fill>) {
    if let Some(x) = f {
        s.keep_interrupted_prefill(x.at as u32);
    }
}

/// The cuts of main's whole loop, copied as they were, `mark` carried.
/// (Port-added pure companion used by the upstream golden test.)
/// Upstream: `prefill_steps_test.zig:11  fn mainCuts`.
#[must_use]
pub fn main_cuts(
    total: usize,
    from: usize,
    rows: usize,
    planned: &[u32],
    kept_marks: &[u32],
) -> Vec<[usize; 2]> {
    let mut out = Vec::new();
    let mut at = from;
    let mut mark = 0usize;
    while at < total {
        let mut end = total.min(at + rows);
        for &boundary in planned {
            let boundary = boundary as usize;
            if boundary > at {
                end = end.min(boundary);
                break;
            }
        }
        while mark < kept_marks.len() && kept_marks[mark] as usize <= at {
            mark += 1;
        }
        if mark < kept_marks.len() {
            end = end.min(kept_marks[mark] as usize);
        }
        out.push([at, end]);
        at = end;
    }
    out
}

/// Rows a tap holds: `rows` from `start`, written at forward `gen` (the
/// scratch's rows until the next forward).
///
/// Upstream: `prefill_steps.zig:45  pub const Held`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub start: u64,
    pub rows: usize,
    /// Upstream's `gen`: the forward generation.
    pub generation: u64,
}

/// Whether `h` holds `[start, start + count)` and no forward has rewritten the
/// scratch since (its gen is `now`).
///
/// Upstream: `prefill_steps.zig:48  pub fn holds`.
#[must_use]
pub fn holds(h: Held, now: u64, start: u64, count: u32) -> bool {
    h.generation == now
        && count > 0
        && start >= h.start
        && start + u64::from(count) <= h.start + h.rows as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell as StdCell, RefCell};
    use std::collections::HashMap;
    use std::rc::Rc;

    use tensorfold_lanes::backend::{
        Backend, DraftRequest, Dtype, Features, Feed, Space, Verified, Window,
    };
    use tensorfold_lanes::config::{Config, Cost};
    use tensorfold_lanes::drafted::Drafted;
    use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
    use tensorfold_lanes::fake::Fake;
    use tensorfold_lanes::stream::{MarkHook, Reuse, Spec};
    use tensorfold_lanes::{Engine, FixedClock};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Chunk { id: u8, at: usize, end: usize },
        Keep(u32),
        Decode(u8),
        Absorb { start: u64, rows: u32 },
    }

    /// Records each chunk run and each kept mark, as backend.zig's Run does on
    /// the device. Upstream: `prefill_steps_test.zig:27  const Rec`.
    struct Rec<'a> {
        log: &'a mut Vec<Event>,
    }

    impl Runner for Rec<'_> {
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

    /// A 29-token prompt at an 8-row cap: planned starts at 3 and 20, a kept
    /// mark at 11.
    const LEN: usize = 29;
    const CAP: usize = 8;
    const CHUNKS: [u32; 2] = [3, 20];
    const MARKS: [u32; 1] = [11];

    fn prompt() -> [u32; LEN] {
        let mut ids = [0u32; LEN];
        for (i, x) in ids.iter_mut().enumerate() {
            *x = (i % 97 + 3) as u32;
        }
        ids
    }

    fn stream<'a>(prompt: &'a [u32], id: &'a str) -> Stream<'a> {
        let mut spec = Spec::new(id, prompt, 4);
        spec.chunks = &CHUNKS;
        spec.reuse = Reuse {
            marks: &MARKS,
            ..Reuse::default()
        };
        Stream::init(spec)
    }

    /// Mirrors `prefill_steps_test.zig:51` "LFM2-MoE Metal steps: one call runs
    /// one chunk at today's cut, and the calls' chunks are the whole loop's".
    #[test]
    fn lfm2_moe_metal_steps_one_call_runs_one_chunk_at_todays_cut_and_the_calls_chunks_are_the_whole_loops()
     {
        let ids = prompt();
        let want = main_cuts(LEN, 0, CAP, &CHUNKS, &MARKS);
        assert_eq!(
            want,
            vec![[0, 3], [3, 11], [11, 19], [19, 20], [20, 28], [28, 29]]
        );
        for later in [false, true] {
            // the whole pass (prefillWith) and a drafting stream's steps
            let mut s = stream(&ids, "s");
            let mut log: Vec<Event> = Vec::new();
            let mut fill = Fill::default();
            for (i, w) in want.iter().enumerate() {
                let before = log.len();
                let done = step(&mut Rec { log: &mut log }, &mut s, &mut fill, CAP, later).unwrap();
                assert_eq!(i + 1 == want.len(), done);
                let ran = log[before..]
                    .iter()
                    .find_map(|e| match *e {
                        Event::Chunk { at, end, .. } => Some([at, end]),
                        _ => None,
                    })
                    .expect("a chunk ran");
                assert_eq!(w, &ran); // exactly today's chunk
                let n = log[before..]
                    .iter()
                    .filter(|e| matches!(e, Event::Chunk { .. }))
                    .count();
                assert_eq!(n, 1); // and only one a call
                assert_eq!(s.fill_at.load(Ordering::Relaxed), w[1] as u32);
                // the mark at 11: kept at once by the whole pass, at the next
                // call's start by a drafting stream
                if i == 1 {
                    assert_eq!(log.len(), if later { 2 } else { 3 });
                }
            }
            assert_eq!(log.len(), 7);
            assert_eq!(Event::Keep(11), log[2]); // before the chunk after it, in both
        }
        // a pass resumed from a kept state at 11 cuts as main's loop does from there
        let resumed = main_cuts(LEN, 11, CAP, &CHUNKS, &MARKS);
        let mut s = stream(&ids, "s");
        let mut log: Vec<Event> = Vec::new();
        let mut fill = Fill { at: 11, mark: None };
        while !step(&mut Rec { log: &mut log }, &mut s, &mut fill, CAP, false).unwrap() {}
        let got: Vec<[usize; 2]> = log
            .iter()
            .filter_map(|e| match *e {
                Event::Chunk { at, end, .. } => Some([at, end]),
                _ => None,
            })
            .collect();
        assert_eq!(resumed, got);
    }

    /// Mirrors `prefill_steps_test.zig:96` "LFM2-MoE Metal steps: a cancel
    /// between chunks keeps the state at the last chunk's end".
    #[test]
    fn lfm2_moe_metal_steps_a_cancel_between_chunks_keeps_the_state_at_the_last_chunks_end() {
        let mut ids = [0u32; LEN];
        for (i, x) in ids.iter_mut().enumerate() {
            *x = (i + 3) as u32;
        }
        let kept: Rc<StdCell<Option<u32>>> = Rc::new(StdCell::new(None));
        let mut s = Stream::init({
            let mut spec = Spec::new("x", &ids, 4);
            spec.chunks = &CHUNKS;
            spec.reuse = Reuse {
                marks: &MARKS,
                ..Reuse::default()
            };
            spec
        });
        {
            let kept = Rc::clone(&kept);
            s.reuse.hook = Some(MarkHook::new(move |_s: *mut Stream<'_>, row: u32| {
                kept.set(Some(row));
            }));
        }
        let mut log: Vec<Event> = Vec::new();
        let mut fill = Fill::default();
        for _ in 0..3 {
            let _ = step(&mut Rec { log: &mut log }, &mut s, &mut fill, CAP, false).unwrap();
        }
        cancel(&mut s, Some(fill));
        assert_eq!(Some(19), kept.get()); // rows 0..19 are in; no chunk ran for the cancel
        let n = log
            .iter()
            .filter(|e| matches!(e, Event::Chunk { .. }))
            .count();
        assert_eq!(n, 3);
        kept.set(None);
        cancel(&mut s, None); // no pass in progress: nothing kept
        assert_eq!(None, kept.get());
    }

    /// The lanes fake with LFM2-MoE's stepping in front: its prompt passes a
    /// chunk a call at `rows` (4 here), logged.
    /// Upstream: `prefill_steps_test.zig:160  const Lfm`.
    struct Lfm {
        fake: Fake,
        fills: HashMap<usize, Fill>,
        log: Rc<RefCell<Vec<Event>>>,
        held: Rc<RefCell<HashMap<usize, Held>>>,
        generation: Rc<StdCell<u64>>,
        prefills: Rc<StdCell<usize>>,
    }

    const LFM_ROWS: usize = 4;

    impl Lfm {
        fn new(log: Rc<RefCell<Vec<Event>>>, prefills: Rc<StdCell<usize>>) -> Self {
            Lfm {
                fake: Fake::new(),
                fills: HashMap::new(),
                log,
                held: Rc::new(RefCell::new(HashMap::new())),
                generation: Rc::new(StdCell::new(0)),
                prefills,
            }
        }
    }

    struct LfmRun<'a> {
        log: &'a Rc<RefCell<Vec<Event>>>,
        held: &'a Rc<RefCell<HashMap<usize, Held>>>,
        generation: &'a Rc<StdCell<u64>>,
    }

    impl Runner for LfmRun<'_> {
        fn run(&mut self, s: &mut Stream<'_>, at: usize, end: usize) -> Result<(), Error> {
            let generation = self.generation.get() + 1;
            self.generation.set(generation);
            self.held.borrow_mut().insert(
                s as *mut Stream<'_> as usize,
                Held {
                    start: at as u64,
                    rows: end - at,
                    generation,
                },
            );
            self.log.borrow_mut().push(Event::Chunk {
                id: s.id.as_bytes()[0],
                at,
                end,
            });
            Ok(())
        }

        fn keep(&mut self, _: &mut Stream<'_>, at: u32) {
            self.log.borrow_mut().push(Event::Keep(at));
        }
    }

    impl Backend for Lfm {
        fn prefill_step(
            &mut self,
            s: *mut Stream<'_>,
            _max_rows: u32,
        ) -> Result<Option<bool>, Error> {
            // Safety: the engine's live boxed stream, under lanes' invariants.
            let stream = unsafe { &mut *s };
            let key = s as usize;
            let mut fill = self.fills.get(&key).copied().unwrap_or_default();
            let drafts = stream.drafts;
            let done = {
                let log = Rc::clone(&self.log);
                let held = Rc::clone(&self.held);
                let generation = Rc::clone(&self.generation);
                let mut run = LfmRun {
                    log: &log,
                    held: &held,
                    generation: &generation,
                };
                step(&mut run, stream, &mut fill, LFM_ROWS, drafts)?
            };
            if done {
                self.fills.remove(&key);
                self.fake.prefill(s)?; // the fake's own state: its tokens follow the whole prompt
                self.prefills.set(self.prefills.get() + 1);
                // Rust's lanes convention: Some(true) while rows remain,
                // Some(false) when the stepped pass is done (inverse of Zig's `done`).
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

        fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
            self.generation.set(self.generation.get() + 1);
            // Safety: the engine's live stream pointer under lanes' invariants.
            let id = unsafe { (*s).id.as_bytes()[0] };
            self.log.borrow_mut().push(Event::Decode(id));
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
            self.generation.set(self.generation.get() + 1);
            for w in windows {
                // Safety: the window's live stream pointer under lanes' invariants.
                let id = unsafe { (*w.stream).id.as_bytes()[0] };
                self.log.borrow_mut().push(Event::Decode(id));
            }
            self.fake.verify(windows, out)
        }

        fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
            self.fake.keep(windows, paths)
        }

        fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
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

        /// `featuresFn`'s rule: the latest chunk's rows, while no forward has
        /// rewritten the scratch.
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
                .ok_or_else(|| Error::Backend("LfmTapsNotHeld".into()))?;
            if !holds(h, self.generation.get(), start, count) {
                return Err(Error::Backend("LfmTapsNotHeld".into()));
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

        fn has_first_row(&self) -> bool {
            self.fake.has_first_row()
        }
    }

    /// Mirrors `prefill_steps_test.zig:202` "LFM2-MoE Metal steps: another
    /// stream decodes between two chunks of a long prompt".
    #[test]
    fn lfm2_moe_metal_steps_another_stream_decodes_between_two_chunks_of_a_long_prompt() {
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
        let mut lfm = Lfm::new(Rc::clone(&log), Rc::clone(&prefills));
        let held = Rc::clone(&lfm.held);
        let generation = Rc::clone(&lfm.generation);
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
        let mut engine = Engine::init(&cfg, &mut lfm, &mut clock);
        assert!(engine.fills()); // the lane host steps this backend's prompts
        {
            let a_ptr: *mut Stream<'_> = &mut a;
            // Safety: `a` is a live stream held in place for the test; the
            // loop re-reads the prefill count each turn.
            while !unsafe { engine.fill_stream(a_ptr, prefills.get() == 0, 0) }.expect("fill a") {}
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
                if let Event::Chunk { id: b'b', .. } = *e {
                    seen.push(i);
                }
            }
            assert_eq!(seen.len(), 3);
            for pair in seen.windows(2) {
                let between = events[pair[0]..pair[1]]
                    .iter()
                    .any(|e| matches!(*e, Event::Decode(b'a')));
                assert!(between);
            }
        }
        // the decodes since rewrote the scratch: b's last chunk's rows are no
        // longer served (StaleLfmTaps' rule)
        assert!(!holds(
            held.borrow()[&(b_ptr as usize)],
            generation.get(),
            8,
            4
        ));
    }

    /// A drafter that records the rows it absorbs and the chunk each came from
    /// (`Features.buffer`: the chunk's start).
    /// Upstream: `prefill_steps_test.zig:252  const Head`.
    struct AbsorbHead {
        log: Rc<RefCell<Vec<Event>>>,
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
                self.log.borrow_mut().push(Event::Absorb {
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

    /// Mirrors `prefill_steps_test.zig:271` "LFM2-MoE Metal steps: a drafter
    /// absorbs every chunk's tapped rows, and a mark keeps after its chunk's
    /// absorb".
    #[test]
    fn lfm2_moe_metal_steps_a_drafter_absorbs_every_chunks_tapped_rows_and_a_mark_keeps_after_its_chunks_absorb()
     {
        let log = Rc::new(RefCell::new(Vec::new()));
        let prefills = Rc::new(StdCell::new(0));
        let lfm = Lfm::new(Rc::clone(&log), prefills);
        let head = AbsorbHead {
            log: Rc::clone(&log),
        };
        let mut wrapped = Drafted::init(Box::new(lfm), Box::new(head)).expect("init");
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
            Event::Chunk {
                id: b'd',
                at: 0,
                end: 4,
            },
            Event::Absorb { start: 0, rows: 4 },
            Event::Chunk {
                id: b'd',
                at: 4,
                end: 8,
            },
            Event::Absorb { start: 4, rows: 4 },
            Event::Keep(8), // the state at 8 is kept once the drafter holds rows 4..8: its context comes with it
            Event::Chunk {
                id: b'd',
                at: 8,
                end: 12,
            },
            Event::Absorb { start: 8, rows: 3 }, // the last: later
        ];
        let got = log.borrow();
        assert_eq!(got.len(), want.len());
        for (w, g) in want.iter().zip(got.iter()) {
            assert_eq!(w, g);
        }
    }

    /// Port-added: chunk cuts with a mark at 8 on a 12-token prompt.
    #[test]
    fn port_added_chunk_cuts_with_a_kept_mark_at_eight() {
        let marks = [8u32];
        let mut at = 0;
        let mut got = Vec::new();
        while at < 12 {
            let end = chunk_end(12, at, 4, &[], &marks);
            got.push([at, end]);
            at = end;
        }
        assert_eq!(got, vec![[0, 4], [4, 8], [8, 12]]);
    }

    /// Port-added: the tap-held window checks generation and range.
    #[test]
    fn port_added_tap_holds_are_contiguous_and_generation_checked() {
        let h = Held {
            start: 8,
            rows: 4,
            generation: 7,
        };
        assert!(holds(h, 7, 8, 4));
        assert!(holds(h, 7, 10, 2));
        assert!(!holds(h, 8, 8, 4)); // stale scratch
        assert!(!holds(h, 7, 8, 0)); // no rows
        assert!(!holds(h, 7, 11, 2)); // past the window
        assert!(!holds(h, 7, 7, 2)); // before the window
    }
}
