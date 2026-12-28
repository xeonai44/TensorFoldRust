//! LFM3 Metal's prompt pass a chunk a call (#3021): today's cuts, one chunk a
//! step, marks kept as each chunk lands.
//!
//! Port of `zig/src/families/lfm3/prefill_steps.zig` (43 lines) and its four
//! pure host tests from `prefill_steps_test.zig` (255 lines).

use tensorfold_lanes::{Error, Stream};

use crate::prefill_control as control;

/// A chunk from `at`: `rows` at most, cut at the next planned chunk start and the
/// next kept mark (main's loop body).
/// Upstream: `prefill_steps.zig:7  pub fn chunkEnd`.
#[must_use]
pub fn chunk_end(len: usize, at: usize, rows: usize, chunks: &[u32], marks: &[u32]) -> usize {
    let mut end = len.min(at + rows);
    for &boundary in chunks {
        if boundary as usize > at {
            end = end.min(boundary as usize);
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

/// What `step` drives on a backend: one chunk's forward and one kept mark.
/// Upstream: `prefill_steps.zig:19  fn step`'s `r` (`run`, `keep`).
pub trait Runner {
    /// Run the chunk `[at, end)`.
    ///
    /// # Errors
    /// The backend's refusal.
    fn run(&mut self, s: &mut Stream<'_>, at: usize, end: usize) -> Result<(), Error>;

    /// Keep the prompt state through `at` tokens.
    fn keep(&mut self, s: &mut Stream<'_>, at: u32);
}

/// One chunk from `at` through `r` (run, keep); true once all in. `whole` asks
/// for a cancel or yield, a step a cancel.
/// Upstream: `prefill_steps.zig:22  pub fn step`.
///
/// # Errors
/// [`Error::Cancelled`] (or [`Error::Yielded`] for a whole pass) or the
/// runner's refusal.
pub fn step<R: Runner>(
    r: &mut R,
    s: &mut Stream<'_>,
    at: &mut usize,
    rows: usize,
    whole: bool,
) -> Result<bool, Error> {
    if whole {
        control::before(s, *at)?;
    } else if s.is_cancelled() {
        s.keep_interrupted_prefill(*at as u32);
        return Err(Error::Cancelled);
    }
    let len = s.prompt().len();
    let end = chunk_end(len, *at, rows, s.chunks, s.reuse.marks);
    r.run(s, *at, end)?;
    *at = end;
    control::completed(s, end); // the forward waits on its command buffer: these rows are in
    if s.reuse.marks.contains(&(end as u32)) {
        r.keep(s, end as u32);
    }
    Ok(end == len)
}

/// The host cancels between chunks: the state at the pass's last chunk end is
/// kept (no prompt work runs).
/// Upstream: `prefill_steps.zig:38  pub fn cancel`.
pub fn cancel(s: &mut Stream<'_>, at: Option<usize>) {
    if let Some(x) = at {
        s.keep_interrupted_prefill(x as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::rc::Rc;
    use std::sync::atomic::Ordering;

    use tensorfold_lanes::backend::{Backend, Features, Feed, Window, Verified, DraftRequest, Begun, Piece};
    use tensorfold_lanes::config::{Config, Cost};
    use tensorfold_lanes::fake::Fake;
    use tensorfold_lanes::stream::{CancelCheck, MarkHook, Reuse, Spec, Stream};
    use tensorfold_lanes::{Engine, Error, FixedClock};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Chunk { id: u8, at: usize, end: usize },
        Keep(u32),
        Decode(u8),
    }

    /// The cuts of main's whole loop (backend.zig's prefillFn before #3021),
    /// copied as they were, `mark` carried.
    /// Upstream: `prefill_steps_test.zig:11  fn mainCuts`.
    fn main_cuts(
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
                if boundary as usize > at {
                    end = end.min(boundary as usize);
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

    /// Records each chunk run and each kept mark, as backend.zig's Run does on
    /// the device.
    /// Upstream: `prefill_steps_test.zig:27  const Rec`.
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

    /// The row a stream's reuse hook last kept, and whether its cancel or yield
    /// check answers yes. Upstream's Zig test globals are mirrored per test
    /// thread so the parallel Rust harness cannot cross-talk.
    #[derive(Default)]
    struct Flags {
        kept: Option<u32>,
        cancelled: bool,
        yielding: bool,
    }

    thread_local! {
        static FLAGS: RefCell<Flags> = RefCell::new(Flags::default());
    }

    fn flags_reset() {
        FLAGS.with(|f| *f.borrow_mut() = Flags::default());
    }

    fn kept() -> Option<u32> {
        FLAGS.with(|f| f.borrow().kept)
    }

    fn set_kept(row: Option<u32>) {
        FLAGS.with(|f| f.borrow_mut().kept = row);
    }

    fn set_cancelled(v: bool) {
        FLAGS.with(|f| f.borrow_mut().cancelled = v);
    }

    fn set_yielding(v: bool) {
        FLAGS.with(|f| f.borrow_mut().yielding = v);
    }

    struct FlagsCancel;
    impl CancelCheck for FlagsCancel {
        fn is_cancelled(&mut self) -> bool {
            FLAGS.with(|f| f.borrow().cancelled)
        }
    }

    struct FlagsYield;
    impl CancelCheck for FlagsYield {
        fn is_cancelled(&mut self) -> bool {
            FLAGS.with(|f| f.borrow().yielding)
        }
    }

    fn checked(ids: &[u32]) -> Stream<'_> {
        let mut spec = Spec::new("x", ids, 4);
        spec.chunks = &CHUNKS;
        spec.reuse = Reuse {
            marks: &MARKS,
            hook: Some(MarkHook::new(move |_s: *mut Stream<'_>, row: u32| {
                set_kept(Some(row));
            })),
            ..Reuse::default()
        };
        spec.cancel_check = Some(Box::new(FlagsCancel));
        spec.yield_check = Some(Box::new(FlagsYield));
        Stream::init(spec)
    }

    fn plain(ids: &[u32], id: &'static str) -> Stream<'static> {
        // The prompt is leaked so the returned stream can outlive this helper's
        // borrow (upstream's stack arrays live for the test scope).
        let prompt: &'static [u32] = Box::leak(ids.to_vec().into_boxed_slice());
        let mut spec = Spec::new(id, prompt, 4);
        spec.chunks = &CHUNKS;
        spec.reuse = Reuse {
            marks: &MARKS,
            ..Reuse::default()
        };
        Stream::init(spec)
    }

    /// Mirrors prefill_steps_test.zig:44 (LFM3 Metal steps: one call runs one
    /// chunk at today's cut, and the calls' chunks are the whole loop's).
    #[test]
    fn lfm3_metal_steps_one_call_runs_one_chunk_at_todays_cut() {
        let ids = prompt();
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
        for whole in [true, false] {
            // the whole pass (prefillFn) and the lane host's steps
            let mut s = plain(&ids, "s");
            let mut log: Vec<Event> = Vec::new();
            let mut at = 0usize;
            for (i, w) in want.iter().enumerate() {
                let before = log.len();
                let done = step(
                    &mut Rec { log: &mut log },
                    &mut s,
                    &mut at,
                    CAP,
                    whole,
                )
                .unwrap();
                assert_eq!(i + 1 == want.len(), done);
                assert_eq!(
                    Event::Chunk {
                        id: b's',
                        at: w[0],
                        end: w[1]
                    },
                    log[before]
                ); // today's chunk
                let n = log[before..]
                    .iter()
                    .filter(|e| matches!(e, Event::Chunk { .. }))
                    .count();
                assert_eq!(n, 1); // and only one a call
                assert_eq!(s.fill_at.load(Ordering::Relaxed), w[1] as u32);
            }
            // the mark at 11 is kept right after the chunk that reaches it, as
            // main's loop kept it
            assert_eq!(log.len(), 7);
            assert_eq!(Event::Keep(11), log[2]);
        }
        // a pass resumed from a kept state at 11 cuts as main's loop does from
        // there
        let resumed = main_cuts(LEN, 11, CAP, &CHUNKS, &MARKS);
        let mut s = plain(&ids, "s");
        let mut log: Vec<Event> = Vec::new();
        let mut at = 11usize;
        while !step(
            &mut Rec { log: &mut log },
            &mut s,
            &mut at,
            CAP,
            false,
        )
        .unwrap()
        {}
        let got: Vec<[usize; 2]> = log
            .iter()
            .filter_map(|e| match *e {
                Event::Chunk { at, end, .. } => Some([at, end]),
                _ => None,
            })
            .collect();
        assert_eq!(resumed, got);
    }

    /// Mirrors prefill_steps_test.zig:105 (LFM3 Metal steps: a cancel between
    /// chunks keeps the state at the last chunk's end).
    #[test]
    fn lfm3_metal_steps_a_cancel_between_chunks_keeps_the_state() {
        let ids = prompt();
        flags_reset();
        let mut s = checked(&ids);
        let mut log: Vec<Event> = Vec::new();
        let mut at = 0usize;
        for _ in 0..3 {
            let _ = step(&mut Rec { log: &mut log }, &mut s, &mut at, CAP, false).unwrap();
        }
        set_kept(None);
        cancel(&mut s, Some(at)); // the host's cancel_prefill
        assert_eq!(Some(19), kept()); // rows 0..19 are in; no chunk ran for the cancel
        set_kept(None);
        cancel(&mut s, None); // no pass in progress: nothing kept
        assert_eq!(None, kept());
        // a step asked after the cancel keeps the same rows and runs nothing, as
        // prefill_control.before does
        set_cancelled(true);
        assert_eq!(
            Err(Error::Cancelled),
            step(&mut Rec { log: &mut log }, &mut s, &mut at, CAP, false)
        );
        assert_eq!(Some(19), kept());
        let n = log
            .iter()
            .filter(|e| matches!(e, Event::Chunk { .. }))
            .count();
        assert_eq!(n, 3);
        flags_reset();
    }

    /// Mirrors prefill_steps_test.zig:129 (LFM3 Metal steps: the whole pass
    /// still yields at a chunk start with its prefix kept; a step leaves it to
    /// the host).
    #[test]
    fn lfm3_metal_steps_the_whole_pass_still_yields_at_a_chunk_start() {
        let ids = prompt();
        flags_reset();
        let mut s = checked(&ids);
        let mut log: Vec<Event> = Vec::new();
        let mut at = 0usize;
        for _ in 0..3 {
            let _ = step(&mut Rec { log: &mut log }, &mut s, &mut at, CAP, true).unwrap();
        }
        set_yielding(true);
        set_kept(None);
        assert_eq!(
            Err(Error::Yielded),
            step(&mut Rec { log: &mut log }, &mut s, &mut at, CAP, true)
        );
        assert_eq!(Some(19), kept()); // prefill_control.before kept the prefix, as main's loop did
        assert_eq!(at, 19);
        // the lane host schedules a stepped pass itself: a yield check does not
        // stop the next chunk
        assert!(!step(&mut Rec { log: &mut log }, &mut s, &mut at, CAP, false).unwrap());
        assert_eq!(at, 20);
        flags_reset();
    }

    /// The lanes fake with LFM3's stepping in front: its prompt passes a chunk a
    /// call at `rows` (4 here), logged.
    /// Upstream: `prefill_steps_test.zig:151  const Lfm`.
    struct Lfm {
        fake: Fake,
        fills: HashMap<usize, usize>,
        log: Rc<RefCell<Vec<Event>>>,
        prefills: Rc<Cell<usize>>,
    }

    const LFM_ROWS: usize = 4;

    impl Lfm {
        fn new() -> Self {
            Lfm {
                fake: Fake::new(),
                fills: HashMap::new(),
                log: Rc::new(RefCell::new(Vec::new())),
                prefills: Rc::new(Cell::new(0)),
            }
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
            let at = self.fills.entry(key).or_insert(0);
            let done = {
                let mut log = self.log.borrow_mut();
                step(
                    &mut Rec { log: &mut log },
                    stream,
                    at,
                    LFM_ROWS,
                    false,
                )?
            };
            if done {
                self.fills.remove(&key);
                self.fake.prefill(s)?; // the fake's own state: its tokens follow the whole prompt
                self.prefills.set(self.prefills.get() + 1);
            }
            // Rust's lanes convention: Some(true) while rows remain, Some(false)
            // when the stepped pass is done (inverse of Zig's `done` bool).
            Ok(Some(!done))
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

        fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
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

        fn features(
            &mut self,
            s: *mut Stream<'_>,
            taps: &[u32],
            start: u64,
            count: u32,
        ) -> Result<Features, Error> {
            self.fake.features(s, taps, start, count)
        }

        fn has_features(&self) -> bool {
            self.fake.has_features()
        }

        fn has_first_row(&self) -> bool {
            self.fake.has_first_row()
        }

        fn has_first_masked(&self) -> bool {
            self.fake.has_first_masked()
        }

        fn first_masked(
            &mut self,
            s: *mut Stream<'_>,
            position: u64,
            mask: &[u32],
        ) -> Result<u64, Error> {
            self.fake.first_masked(s, position, mask)
        }
    }

    /// Mirrors prefill_steps_test.zig:171 (LFM3 Metal steps: another stream
    /// decodes between two chunks of a long prompt).
    #[test]
    fn lfm3_metal_steps_another_stream_decodes_between_two_chunks() {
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
        let cfg: &'static Config =
            Box::leak(Box::new(Config::new(&model, 16, 15).expect("the test config")));
        let mut lfm = Lfm::new();
        let prefills = Rc::clone(&lfm.prefills);
        let log = Rc::clone(&lfm.log);
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let mut engine = Engine::init(cfg, &mut lfm, clock);
        assert!(engine.fills()); // the lane host steps this backend's prompts (lane_host_fill.zig)
        let short: &'static [u32] = Box::leak(Box::new([5u32, 6, 7]));
        let long: &'static [u32] =
            Box::leak(Box::new([1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]));
        let mut a = Stream::init({
            let mut spec = Spec::new("a", short, 20);
            spec.drafts = false;
            spec
        });
        let mut b = Stream::init({
            let mut spec = Spec::new("b", long, 4);
            spec.drafts = false;
            spec
        });
        {
            let a_ptr: *mut Stream<'_> = &mut a;
            let first = prefills.get() == 0;
            // Safety: `a` is a live, boxed-at-use stream under lanes' invariants.
            while !unsafe { engine.fill_stream(a_ptr, first, 0) }.unwrap() {}
        }
        let mut first = true;
        let b_ptr: *mut Stream<'_> = &mut b;
        // Safety: `b` stays live and unmoved through this loop.
        while !unsafe { engine.fill_stream(b_ptr, first, 0) }.unwrap() {
            first = false;
            engine.step().unwrap(); // stream a's round between b's chunks
        }
        while engine.active_count() > 0 {
            engine.step().unwrap();
        }
        // b's three chunks, each followed by a's decode before the next
        let log = log.borrow();
        let mut seen: Vec<usize> = Vec::new();
        for (i, e) in log.iter().enumerate() {
            if let Event::Chunk { id: b'b', .. } = *e {
                seen.push(i);
            }
        }
        assert_eq!(seen.len(), 3);
        for pair in seen.windows(2) {
            let between = log[pair[0]..pair[1]]
                .iter()
                .any(|e| matches!(*e, Event::Decode(b'a')));
            assert!(between);
        }
    }

    // Keep the upstream `Begun`/`Piece` imports referenced for the trait's
    // optional surface parity without extra wrapper methods.
    #[allow(dead_code)]
    fn _backend_types(_: Option<Begun>, _: Option<Piece<'_>>) {}
}
