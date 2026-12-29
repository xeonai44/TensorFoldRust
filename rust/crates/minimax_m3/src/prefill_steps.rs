//! MiniMax-M3 Metal's prompt pass a chunk a call (#3021): today's cuts, a chunk
//! a step, marks after the absorb.
//!
//! Port of `zig/src/families/minimax_m3/prefill_steps.zig` (52 lines) and its
//! host tests from `prefill_steps_test.zig`. The Metal wrapper's recording
//! behavior is adapted to a safe Rust `Backend` harness (`Mm`) and a `Drafter`
//! harness (`Head`); the lanes engine and `Drafted` stepped pass drive both
//! walks (a stream decoding between another's chunks, a drafter absorbing each
//! chunk's taps).

use std::sync::atomic::Ordering;

use tensorfold_lanes::Stream;

/// A chunk from `at`: `rows` at most, cut at a planned chunk start and a kept
/// mark inside it (main's feed loop body).
///
/// Upstream: `prefill_steps.zig:7  pub fn chunkEnd`.
#[must_use]
pub fn chunk_end(len: usize, at: usize, rows: usize, chunks: &[u32], marks: &[u32]) -> usize {
    let mut end = len.min(at + rows);
    for &x in chunks {
        let x = x as usize;
        if x > at && x < end {
            end = x;
        }
    }
    for &x in marks {
        let x = x as usize;
        if x > at && x < end {
            end = x;
        }
    }
    end
}

/// A stream's pass in progress: its next chunk's first row, and a mark kept
/// once its drafter has absorbed the chunk.
///
/// Upstream: `prefill_steps.zig:19  pub const Fill`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fill {
    pub at: usize,
    pub mark: Option<u32>,
}

/// What `step` drives on a backend: one chunk's forward and one kept mark.
///
/// Upstream: `prefill_steps.zig:22  pub fn step` (its `r` parameter, `run` and
/// `keep`).
pub trait Runner {
    /// Run the chunk `[at, end)`.
    ///
    /// # Errors
    /// The backend's refusal.
    fn run(&mut self, s: &mut Stream<'_>, at: usize, end: usize) -> Result<(), tensorfold_lanes::Error>;

    /// Keep the prompt state through `at` tokens.
    fn keep(&mut self, s: &mut Stream<'_>, at: u32);
}

/// One chunk of `s` from `f.at` through `r` (`run`, `keep`); `later` keeps
/// marks at the next call. True once all in.
///
/// Upstream: `prefill_steps.zig:22  pub fn step`.
///
/// # Errors
/// `Cancelled` when the stream is cancelled before the chunk, or the runner's
/// refusal.
pub fn step<R: Runner>(
    r: &mut R,
    s: &mut Stream<'_>,
    f: &mut Fill,
    rows: usize,
    later: bool,
) -> Result<bool, tensorfold_lanes::Error> {
    if let Some(m) = f.mark {
        // the drafter absorbed the last chunk: the state kept there carries its
        // context
        r.keep(s, m);
    }
    f.mark = None;
    if s.is_cancelled() {
        return Err(tensorfold_lanes::Error::Cancelled);
    }
    let len = s.prompt().len();
    let end = chunk_end(len, f.at, rows, s.chunks, s.reuse.marks);
    r.run(s, f.at, end)?;
    s.fill_at
        .store(u32::try_from(end).unwrap_or(u32::MAX), Ordering::Relaxed);
    f.at = end;
    let end32 = u32::try_from(end).unwrap_or(u32::MAX);
    if s.reuse.marks.contains(&end32) {
        if later && end < len {
            f.mark = Some(end32);
        } else {
            r.keep(s, end32);
        }
    }
    Ok(end == len)
}

/// The host cancels between chunks: the state at the pass's last chunk end is
/// kept (no prompt work runs).
///
/// Upstream: `prefill_steps.zig:38  pub fn cancel` and
/// `stream.zig:397  keepInterruptedPrefill`.
pub fn cancel(s: &mut Stream<'_>, f: Option<Fill>) {
    if let Some(x) = f {
        let sp: *mut Stream<'_> = s;
        if let Some(hook) = s.reuse.hook.as_mut() {
            hook.at(sp, u32::try_from(x.at).unwrap_or(u32::MAX));
        }
    }
}

/// Rows a scratch holds: `rows` from `start`, written at forward `gen` (until
/// the next forward rewrites it).
///
/// Upstream: `prefill_steps.zig:43  pub const Held`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub start: u64,
    pub rows: usize,
    /// Upstream's `gen`: the forward generation that wrote the rows.
    pub generation: u64,
}

/// Whether `h` holds `[start, start + count)` and no forward has rewritten the
/// scratch since (its gen is `now`).
///
/// Upstream: `prefill_steps.zig:46  pub fn holds`.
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
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::rc::Rc;
    use tensorfold_lanes::backend::{Backend, Dtype, Features, Feed, Space, Verified, Window};
    use tensorfold_lanes::config::{Config, Cost};
    use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
    use tensorfold_lanes::fake::Fake;
    use tensorfold_lanes::stream::{Reuse, Spec};
    use tensorfold_lanes::{FixedClock, Stream};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Chunk { id: u8, at: usize, end: usize },
        Keep(u32),
        Decode(u8),
        Absorb { start: u64, rows: u32 },
    }

    /// Records each chunk run and each kept mark, as `prompt_pass.zig`'s `Run`
    /// does on the device.
    ///
    /// Upstream: `prefill_steps_test.zig:27  const Rec`.
    struct Rec {
        log: Vec<Event>,
    }

    impl Runner for Rec {
        fn run(
            &mut self,
            s: &mut Stream<'_>,
            at: usize,
            end: usize,
        ) -> Result<(), tensorfold_lanes::Error> {
            self.log.push(Event::Chunk {
                id: s.id.as_bytes()[0],
                at,
                end,
            });
            Ok(())
        }

        fn keep(&mut self, _s: &mut Stream<'_>, at: u32) {
            self.log.push(Event::Keep(at));
        }
    }

    /// The cuts of main's feed loop (backend.zig before #3021), copied as they
    /// were: rows from `base`, cuts inside a chunk.
    ///
    /// Upstream: `prefill_steps_test.zig:11  fn mainCuts`.
    fn main_cuts(
        total: usize,
        base: usize,
        rows: usize,
        planned: &[u32],
        kept_marks: &[u32],
    ) -> Vec<[usize; 2]> {
        let mut out = Vec::new();
        let n = total - base; // feed's ids: the prompt past the restored state
        let mut at: usize = 0;
        while at < n {
            let mut end = n.min(at + rows);
            for &x in planned {
                let x = x as usize;
                if x > base + at && x < base + end {
                    end = x - base;
                }
            }
            for &x in kept_marks {
                let x = x as usize;
                if x > base + at && x < base + end {
                    end = x - base;
                }
            }
            out.push([base + at, base + end]);
            at = end;
        }
        out
    }

    /// A 29-token prompt at an 8-row cap: planned starts at 3 and 20, a kept
    /// mark at 11.
    const LEN: usize = 29;
    const CAP: usize = 8;
    const CHUNKS: [u32; 2] = [3, 20];
    const MARKS: [u32; 1] = [11];

    fn stream<'a>(prompt: &'a [u32], id: &'a str) -> Stream<'a> {
        let mut spec = Spec::new(id, prompt, 4);
        spec.chunks = &CHUNKS;
        spec.reuse = Reuse {
            marks: &MARKS,
            ..Reuse::default()
        };
        Stream::init(spec)
    }

    /// Mirrors prefill_steps_test.zig:51: grouped expert widths require the Q8
    /// opt-in (the same table as expert_choice.rs).
    #[test]
    fn grouped_expert_widths_require_the_q8_opt_in() {
        use crate::expert_choice::grouped_expert_slot;
        for q8_opt_in in [false, true] {
            assert_eq!(grouped_expert_slot(3, q8_opt_in), Some(0));
            assert_eq!(grouped_expert_slot(4, q8_opt_in), Some(1));
            for bits in [0, 1, 2, 5, 6, 7, 9, 255] {
                assert_eq!(grouped_expert_slot(bits, q8_opt_in), None);
            }
        }
        assert_eq!(grouped_expert_slot(8, false), None);
        assert_eq!(grouped_expert_slot(8, true), Some(2));
    }

    /// Mirrors prefill_steps_test.zig:64: one call runs one chunk at today's
    /// cut, and the calls' chunks are the whole loop's.
    #[test]
    fn one_call_runs_one_chunk_at_todays_cut_and_the_calls_chunks_are_the_whole_loops() {
        let ids: Vec<u32> = (0..LEN).map(|i| (i % 97 + 3) as u32).collect();
        let want = main_cuts(LEN, 0, CAP, &CHUNKS, &MARKS);
        assert_eq!(
            want,
            vec![
                [0, 3],
                [3, 11],
                [11, 19],
                [19, 20],
                [20, 28],
                [28, 29]
            ]
        );
        for later in [false, true] {
            let mut s = stream(&ids, "s");
            let mut rec = Rec { log: Vec::new() };
            let mut f = Fill { at: 0, mark: None };
            for (i, w) in want.iter().enumerate() {
                let before = rec.log.len();
                let done =
                    step(&mut rec, &mut s, &mut f, CAP, later).expect("the fake runner runs");
                assert_eq!(i + 1 == want.len(), done);
                let mut chunks = 0usize;
                let mut ran = None;
                for e in &rec.log[before..] {
                    if let Event::Chunk { at, end, .. } = *e {
                        chunks += 1;
                        if ran.is_none() {
                            ran = Some([at, end]);
                        }
                    }
                }
                assert_eq!(ran, Some(*w)); // exactly today's chunk
                assert_eq!(chunks, 1); // and only one a call
                assert_eq!(s.fill_at.load(Ordering::Relaxed), w[1] as u32);
                // the mark at 11: kept at once by the whole pass, at the next
                // call's start by a drafting stream
                if i == 1 {
                    assert_eq!(rec.log.len(), if later { 2 } else { 3 });
                }
            }
            assert_eq!(rec.log.len(), 7);
            assert_eq!(rec.log[2], Event::Keep(11)); // before the chunk after it, in both
            assert_eq!(
                rec.log.last(),
                Some(&Event::Chunk {
                    id: b's',
                    at: 28,
                    end: 29
                })
            );
        }
        // a pass resumed from a kept state at 11 cuts as main's loop does from
        // there
        let resumed = main_cuts(LEN, 11, CAP, &CHUNKS, &MARKS);
        let mut s = stream(&ids, "s");
        let mut rec = Rec { log: Vec::new() };
        let mut f = Fill {
            at: 11,
            mark: None,
        };
        while !step(&mut rec, &mut s, &mut f, CAP, false).expect("the fake runner runs") {}
        let got: Vec<[usize; 2]> = rec
            .log
            .iter()
            .filter_map(|e| match *e {
                Event::Chunk { at, end, .. } => Some([at, end]),
                _ => None,
            })
            .collect();
        assert_eq!(got, resumed);
    }

    /// Mirrors prefill_steps_test.zig:109: a cancel between chunks keeps the
    /// state at the last chunk's end.
    #[test]
    fn a_cancel_between_chunks_keeps_the_state_at_the_last_chunks_end() {
        let ids: Vec<u32> = (0..LEN).map(|i| (i + 3) as u32).collect();
        let kept = Rc::new(Cell::new(None::<u32>));
        let hook_kept = Rc::clone(&kept);
        let mut spec = Spec::new("x", &ids, 4);
        spec.chunks = &CHUNKS;
        spec.reuse = Reuse {
            marks: &MARKS,
            hook: Some(tensorfold_lanes::stream::MarkHook::new(
                move |_s: *mut Stream<'_>, row: u32| {
                    hook_kept.set(Some(row));
                },
            )),
            ..Reuse::default()
        };
        let mut s = Stream::init(spec);
        let mut rec = Rec { log: Vec::new() };
        let mut f = Fill { at: 0, mark: None };
        for _ in 0..3 {
            assert!(!step(&mut rec, &mut s, &mut f, CAP, false).expect("the fake runner runs"));
        }
        cancel(&mut s, Some(f));
        assert_eq!(kept.get(), Some(19)); // rows 0..19 are in; no chunk ran for the cancel
        let chunks = rec
            .log
            .iter()
            .filter(|e| matches!(e, Event::Chunk { .. }))
            .count();
        assert_eq!(chunks, 3);
        kept.set(None);
        cancel(&mut s, None); // no pass in progress: nothing kept
        assert_eq!(kept.get(), None);
    }

    /// Port-added: a cancelled stream refuses the next chunk before running it.
    #[test]
    fn port_added_cancelled_stream_stops_before_the_next_chunk() {
        struct Cancelled;
        impl tensorfold_lanes::stream::CancelCheck for Cancelled {
            fn is_cancelled(&mut self) -> bool {
                true
            }
        }
        let ids: Vec<u32> = (0..LEN).map(|i| i as u32).collect();
        let mut spec = Spec::new("c", &ids, 4);
        spec.chunks = &CHUNKS;
        spec.cancel_check = Some(Box::new(Cancelled));
        let mut s = Stream::init(spec);
        let mut rec = Rec { log: Vec::new() };
        let mut f = Fill { at: 0, mark: None };
        assert_eq!(
            step(&mut rec, &mut s, &mut f, CAP, false),
            Err(tensorfold_lanes::Error::Cancelled)
        );
        assert!(rec.log.is_empty());
        assert_eq!(f.at, 0);
    }

    /// Port-added: the tap-held window checks generation and range (upstream
    /// prefill_steps_test.zig:215's generation rule).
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
        assert!(!holds(
            Held {
                start: 0,
                rows: 0,
                generation: 0
            },
            0,
            0,
            1
        ));
    }

    /// The lanes fake with MiniMax-M3's stepping in front: its prompt passes a
    /// chunk a call at `rows` (4 here), logged. The recorder lives in shared
    /// `Rc<RefCell<_>>`/`Rc<Cell<_>>` handles because Rust's safe `Engine` holds
    /// the backend mutably (upstream's `Mm.current` static aliases it).
    /// Upstream: `prefill_steps_test.zig:139  const Mm`.
    struct Mm {
        fake: Fake,
        fills: HashMap<usize, Fill>,
        log: Rc<RefCell<Vec<Event>>>,
        held: Rc<RefCell<HashMap<usize, Held>>>,
        forward_gen: Rc<Cell<u64>>,
        prefills: Rc<Cell<usize>>,
    }

    const MM_ROWS: usize = 4;

    impl Mm {
        fn new(log: Rc<RefCell<Vec<Event>>>, prefills: Rc<Cell<usize>>) -> Self {
            Mm {
                fake: Fake::new(),
                fills: HashMap::new(),
                log,
                held: Rc::new(RefCell::new(HashMap::new())),
                forward_gen: Rc::new(Cell::new(0)),
                prefills,
            }
        }
    }

    struct Run<'a> {
        log: &'a Rc<RefCell<Vec<Event>>>,
        held: &'a Rc<RefCell<HashMap<usize, Held>>>,
        forward_gen: &'a Rc<Cell<u64>>,
    }

    impl Runner for Run<'_> {
        fn run(&mut self, s: &mut Stream<'_>, at: usize, end: usize) -> Result<(), tensorfold_lanes::Error> {
            let generation = self.forward_gen.get() + 1;
            self.forward_gen.set(generation);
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

        fn keep(&mut self, _s: &mut Stream<'_>, at: u32) {
            self.log.borrow_mut().push(Event::Keep(at));
        }
    }

    impl Backend for Mm {
        fn prefill_step(
            &mut self,
            s: *mut Stream<'_>,
            _max_rows: u32,
        ) -> Result<Option<bool>, tensorfold_lanes::Error> {
            // Safety: the engine's live boxed stream, under lanes' invariants.
            let stream = unsafe { &mut *s };
            let key = s as usize;
            let mut fill = self.fills.get(&key).copied().unwrap_or(Fill { at: 0, mark: None });
            let drafts = stream.drafts;
            let log = Rc::clone(&self.log);
            let held = Rc::clone(&self.held);
            let forward_gen = Rc::clone(&self.forward_gen);
            let done = {
                let mut run = Run {
                    log: &log,
                    held: &held,
                    forward_gen: &forward_gen,
                };
                step(&mut run, stream, &mut fill, MM_ROWS, drafts)?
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

        fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), tensorfold_lanes::Error> {
            self.fake.prefill(s)
        }

        fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, tensorfold_lanes::Error> {
            self.fake.first(s, position)
        }

        fn first_masked(
            &mut self,
            s: *mut Stream<'_>,
            position: u64,
            mask: &[u32],
        ) -> Result<u64, tensorfold_lanes::Error> {
            self.fake.first_masked(s, position, mask)
        }

        fn queue(
            &mut self,
            s: *mut Stream<'_>,
            feed: Feed,
            position: u64,
        ) -> Result<u64, tensorfold_lanes::Error> {
            self.forward_gen.set(self.forward_gen.get() + 1);
            // Safety: the engine's live stream pointer under lanes' invariants.
            let id = unsafe { (*s).id.as_bytes()[0] };
            self.log.borrow_mut().push(Event::Decode(id));
            self.fake.queue(s, feed, position)
        }

        fn read(&mut self, handle: u64) -> Result<u32, tensorfold_lanes::Error> {
            self.fake.read(handle)
        }

        fn verify(
            &mut self,
            windows: &[Window<'_>],
            out: &mut [Verified<'_>],
        ) -> Result<(), tensorfold_lanes::Error> {
            self.forward_gen.set(self.forward_gen.get() + 1);
            for w in windows {
                // Safety: the window's live stream pointer under lanes' invariants.
                let id = unsafe { (*w.stream).id.as_bytes()[0] };
                self.log.borrow_mut().push(Event::Decode(id));
            }
            self.fake.verify(windows, out)
        }

        fn keep(
            &mut self,
            windows: &[Window<'_>],
            paths: &[&[u32]],
        ) -> Result<(), tensorfold_lanes::Error> {
            self.fake.keep(windows, paths)
        }

        fn draft(
            &mut self,
            requests: &[tensorfold_lanes::backend::DraftRequest<'_, '_>],
        ) -> Result<(), tensorfold_lanes::Error> {
            self.fake.draft(requests)
        }

        fn release(&mut self, s: *mut Stream<'_>) {
            self.fake.release(s)
        }

        fn prepare_features(&mut self, _taps: &[u32]) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }

        fn has_features(&self) -> bool {
            true
        }

        /// `featuresFn`'s stepped rule: the latest chunk's rows, while no
        /// forward has rewritten their scratch.
        fn features(
            &mut self,
            s: *mut Stream<'_>,
            _taps: &[u32],
            start: u64,
            count: u32,
        ) -> Result<Features, tensorfold_lanes::Error> {
            let h = *self
                .held
                .borrow()
                .get(&(s as usize))
                .ok_or_else(|| tensorfold_lanes::Error::Backend("MiniMaxTapsNotHeld".into()))?;
            if !holds(h, self.forward_gen.get(), start, count) {
                return Err(tensorfold_lanes::Error::Backend("MiniMaxTapsNotHeld".into()));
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

    /// Mirrors `prefill_steps_test.zig:215`: another stream decodes between two
    /// chunks of a long prompt.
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
            ..tensorfold_lanes::Model::default()
        };
        let cfg = Config::new(&model, 16, 15).expect("the test config");
        let log = Rc::new(RefCell::new(Vec::new()));
        let prefills = Rc::new(Cell::new(0));
        let mut mm = Mm::new(Rc::clone(&log), Rc::clone(&prefills));
        let held = Rc::clone(&mm.held);
        let forward_gen = Rc::clone(&mm.forward_gen);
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
        let mut engine = tensorfold_lanes::Engine::init(&cfg, &mut mm, &mut clock);
        assert!(engine.fills()); // the lane host steps this backend's prompts (lane_host_fill.zig)
        {
            let a_ptr: *mut Stream<'_> = &mut a;
            // Safety: `a` is a live stream held in place for the test; upstream's
            // loop re-reads the fake's prefill count each turn.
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
        assert!(engine.fills());
        // the decodes since rewrote the scratch: b's last chunk's rows are no
        // longer served (featuresFn's gen rule)
        let held_b = held.borrow()[&(b_ptr as usize)];
        assert!(!holds(held_b, forward_gen.get(), 8, 4));
    }

    /// A drafter that records the rows it absorbs and the chunk each came from
    /// (`Features.buffer`: the chunk's start).
    /// Upstream: `prefill_steps_test.zig:258  const Head`.
    struct Head {
        log: Rc<RefCell<Vec<Event>>>,
    }

    impl Drafter for Head {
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

        fn open(&mut self, _s: *mut Stream<'_>) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }

        fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), tensorfold_lanes::Error> {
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

        fn hold_legacy(&mut self, _items: &[Hold<'_, '_>]) -> Result<(), tensorfold_lanes::Error> {
            Ok(())
        }

        fn held(
            &mut self,
            _streams: &[*mut Stream<'_>],
            out: &mut [&mut [u32]],
        ) -> Result<(), tensorfold_lanes::Error> {
            for o in out {
                o.fill(0);
            }
            Ok(())
        }

        fn release(&mut self, _s: *mut Stream<'_>) {}
    }

    /// Mirrors `prefill_steps_test.zig:284`: a drafter absorbs every chunk's
    /// tapped rows, and a mark keeps after its chunk's absorb.
    #[test]
    fn a_drafter_absorbs_every_chunks_tapped_rows_and_a_mark_keeps_after_its_chunks_absorb() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let prefills = Rc::new(Cell::new(0));
        let mm = Mm::new(Rc::clone(&log), prefills);
        let head = Head {
            log: Rc::clone(&log),
        };
        let mut wrapped =
            tensorfold_lanes::drafted::Drafted::init(Box::new(mm), Box::new(head)).expect("init");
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
}
