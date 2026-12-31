//! Lazy absorb: depth-0 rows owed, absorbed before the next hold, leave the
//! eager drafter's state (ring wrap, limits).
//!
//! Port of `zig/src/core/lanes/drafted_lazy_test.zig` (220 lines; 6 walks).
//! Reuses `tests/harness` (`FakeDrafter`, `Shared`, `run`, `Case`).
//! Labelled adaptations: upstream's `Ring`/`Steps` raw-pointer backends
//! become `Backend` impls over `Rc<RefCell<RingState>>`; the harness drafter
//! lane is read through `lane_history`/`lane_held`; upstream's
//! `dt.lazy_rows` global is the harness `LAZY_ROWS` atomic; the drafter's
//! shared state is `Rc<RefCell<_>>`.

mod harness;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::Ordering;

use harness::{FakeDrafter, LAZY_ROWS, LONG, Shared};
use tensorfold_engine::Sampling;
use tensorfold_lanes::Error;
use tensorfold_lanes::backend::{
    Backend, DraftRequest, Dtype, Features, Feed, Space, Verified, Window,
};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::OWED_MAX;
use tensorfold_lanes::stream::{Spec, Stream};

const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
const SAMPLED: Sampling = Sampling {
    seed: 5,
    temperature: 0.7,
    top_k: 0,
    top_p: 0.95,
    min_p: 0.0,
};
const TOKENS: usize = 1024;

/// A target holding each position's token as its tapped row, in a ring of
/// `KEEP` positions, `VIEW` rows a read (drafted_lazy_test.zig:13 Ring).
struct RingState {
    tokens: Vec<u32>,
    written: u64,
    refused: u32,
}

#[derive(Clone)]
struct Ring {
    state: Rc<RefCell<RingState>>,
}

impl Ring {
    const KEEP: u64 = 256;
    const VIEW: u32 = 64;

    fn new() -> Ring {
        Ring {
            state: Rc::new(RefCell::new(RingState {
                tokens: (0..TOKENS).map(|p| ((p * 7 + 3) % 97) as u32).collect(),
                written: 0,
                refused: 0,
            })),
        }
    }

    fn tokens(&self) -> Vec<u32> {
        self.state.borrow().tokens.clone()
    }

    fn write(&self, written: u64) {
        self.state.borrow_mut().written = written;
    }

    fn refused(&self) -> u32 {
        self.state.borrow().refused
    }

    fn features_at(&self, start: u64, n: u32) -> Result<Features, Error> {
        let mut st = self.state.borrow_mut();
        if n > Ring::VIEW
            || start + u64::from(n) > st.written
            || start < st.written.saturating_sub(Ring::KEEP)
        {
            st.refused += 1;
            return Err(Error::RowsNotHeld);
        }
        Ok(Features {
            buffer: st.tokens.as_ptr() as u64,
            offset: start * 4,
            rows: n,
            row_bytes: 4,
            space: Space::Host,
            dtype: Dtype::U32,
            device: 0,
            ready: None,
            normalized: None,
        })
    }
}

impl Backend for Ring {
    fn prefill(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
        Ok(())
    }
    fn first(&mut self, _s: *mut Stream<'_>, _position: u64) -> Result<u64, Error> {
        Ok(0)
    }
    fn queue(&mut self, _s: *mut Stream<'_>, _feed: Feed, _position: u64) -> Result<u64, Error> {
        Ok(0)
    }
    fn read(&mut self, _handle: u64) -> Result<u32, Error> {
        Ok(0)
    }
    fn verify(&mut self, _w: &[Window<'_>], _out: &mut [Verified<'_>]) -> Result<(), Error> {
        Ok(())
    }
    fn keep(&mut self, _w: &[Window<'_>], _paths: &[&[u32]]) -> Result<(), Error> {
        Ok(())
    }
    fn draft(&mut self, _r: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        Ok(())
    }
    fn release(&mut self, _s: *mut Stream<'_>) {}
    fn features(
        &mut self,
        _s: *mut Stream<'_>,
        _taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        self.features_at(start, count)
    }
    fn has_features(&self) -> bool {
        true
    }
}

/// What one run leaves: the drafter's rows by position, its held drafts at
/// every hold, its absorb calls (drafted_lazy_test.zig:47 Run).
struct Run {
    history: Vec<u32>,
    held: Vec<[u32; 3]>,
    absorbs: u32,
    refused: u32,
    holds: u32,
}

/// Rounds of 1-3 kept rows from position 8 to past 600:
/// `holds_every`-th round holds 3 drafts, the rest depth 0
/// (drafted_lazy_test.zig:50 run).
fn run(lazy: u32, holds_every: usize) -> Run {
    let ring = Ring::new();
    let all = ring.tokens();
    let prompt: Vec<u32> = all[..8].to_vec();
    let shared = Shared::new(FakeDrafter::default());
    let fd = shared.inner();
    fd.borrow_mut().facts_mut().lazy_rows = lazy;
    let mut x = Drafted::init(Box::new(ring.clone()), Box::new(shared)).unwrap();
    let mut s = Box::new(Stream::init(Spec {
        id: "lazy",
        ..Spec::new("lazy", &prompt, 900)
    }));
    x.adopt(&mut *s).unwrap();
    let mut out = Run {
        history: Vec::new(),
        held: Vec::new(),
        absorbs: 0,
        refused: 0,
        holds: 0,
    };
    let mut start: u64 = 8;
    let mut round: usize = 0;
    while start < 600 {
        let kept: usize = 1 + (round * 5 + 1) % 3;
        ring.write(start + kept as u64);
        let depth: u32 = if round % holds_every == holds_every - 1 {
            3
        } else {
            0
        };
        let rows = [0u32, 1, 2];
        let follow: Vec<u32> = all[start as usize + 1..start as usize + 1 + kept].to_vec();
        let request = DraftRequest {
            follow: &follow,
            rows: Some(&rows[..kept]),
            start,
            position: start + kept as u64 + 1,
            depth,
            ..DraftRequest::new(&mut *s, &follow, start, start + kept as u64 + 1, depth)
        };
        Backend::draft(&mut x, &[request]).unwrap();
        if depth > 0 {
            let held = fd
                .borrow()
                .lane_held(&*s as *const Stream<'_>)
                .expect("the lane is open");
            out.held.push([held[0], held[1], held[2]]);
            out.holds += 1;
        }
        start += kept as u64;
        round += 1;
    }
    // the stream's last rows: a final hold pays what is owed, so both runs
    // end on the same state
    ring.write(start + 1);
    let follow: Vec<u32> = all[start as usize + 1..start as usize + 2].to_vec();
    let rows = [0u32];
    let request = DraftRequest {
        follow: &follow,
        rows: Some(&rows),
        start,
        position: start + 2,
        depth: 1,
        ..DraftRequest::new(&mut *s, &follow, start, start + 2, 1)
    };
    Backend::draft(&mut x, &[request]).unwrap();
    {
        let head = fd.borrow();
        out.history = head
            .lane_history(&*s as *const Stream<'_>)
            .expect("the lane is open");
        out.absorbs = head.absorbs;
    }
    out.refused = ring.refused();
    out
}

fn expect_same(eager: &Run, lazy: &Run) {
    assert_eq!(eager.history.len(), lazy.history.len());
    assert_eq!(eager.history, lazy.history);
    assert_eq!(eager.holds, lazy.holds);
    assert_eq!(eager.held, lazy.held);
    assert_eq!(lazy.refused, 0);
}

/// Upstream: `drafted_lazy_test.zig:100  test "lazy absorb: owed depth-0 rows
/// absorbed before the next hold give the eager drafter's rows and drafts"`.
#[test]
fn owed_depth_zero_rows_absorbed_before_the_next_hold_give_the_eager_drafters_rows_and_drafts() {
    let eager = run(0, 4);
    let lazy = run(OWED_MAX as u32, 4);
    expect_same(&eager, &lazy);
    assert!(lazy.absorbs < eager.absorbs); // depth-0 rounds made no absorb call of their own
}

/// Upstream: `drafted_lazy_test.zig:107  test "lazy absorb: a stream that
/// never holds flushes at the owed limit, past the target ring's wrap"`.
#[test]
fn a_stream_that_never_holds_flushes_at_the_owed_limit_past_the_target_rings_wrap() {
    let eager = run(0, 1000);
    for limit in [47u32, 48, 49, OWED_MAX as u32] {
        let lazy = run(limit, 1000);
        expect_same(&eager, &lazy);
        // about one flush a limit's rows: 600 positions, never a view past the
        // target's ring
        assert!(
            lazy.absorbs <= 600 / (limit - 2) + 2,
            "limit {limit}: absorbs {}",
            lazy.absorbs
        );
    }
}

/// Upstream: `drafted_lazy_test.zig:120  test "lazy absorb: through the engine,
/// a lazy drafter's prompt rows and owed rows give the same rounds"`.
#[test]
fn through_the_engine_a_lazy_drafters_prompt_rows_and_owed_rows_give_the_same_rounds() {
    let cases = [
        harness::Case {
            prompt: &P1,
            max_new: 60,
            ..harness::Case::default()
        },
        harness::Case {
            prompt: LONG,
            sampling: Some(SAMPLED),
            max_new: 50,
            ..harness::Case::default()
        },
    ];
    let eager = harness::run(&cases, harness::Mode::Wrapped, true);
    LAZY_ROWS.store(OWED_MAX as u32, Ordering::Relaxed);
    let lazy = harness::run(&cases, harness::Mode::Wrapped, true);
    LAZY_ROWS.store(0, Ordering::Relaxed);
    assert_eq!(eager.tokens, lazy.tokens);
    assert_eq!(eager.drafted, lazy.drafted);
    assert_eq!(eager.accepted, lazy.accepted);
    assert!(lazy.head.borrow().prompt_rows > 0); // the prompts' rows reached the drafter
}

/// Absorb calls of a 40-token prompt pass into an eager drafter for a reply
/// of `max_new` tokens (drafted_lazy_test.zig:136 promptAbsorbs).
fn prompt_absorbs(max_new: u32) -> u32 {
    let ring = Ring::new();
    ring.write(40);
    let prompt: Vec<u32> = ring.tokens()[..40].to_vec();
    let shared = Shared::new(FakeDrafter::default());
    let fd = shared.inner();
    let mut x = Drafted::init(Box::new(ring), Box::new(shared)).unwrap();
    let mut s = Stream::init(Spec {
        id: "one",
        ..Spec::new("one", &prompt, max_new)
    });
    Backend::prefill(&mut x, &mut s).unwrap();
    fd.borrow().absorbs
}

/// Upstream: `drafted_lazy_test.zig:150  test "lazy absorb: a one-token reply's
/// prompt pass absorbs nothing, a two-token reply's absorbs its rows"`.
#[test]
fn a_one_token_replys_prompt_pass_absorbs_nothing_a_two_token_replys_absorbs_its_rows() {
    assert_eq!(prompt_absorbs(1), 0);
    assert_eq!(prompt_absorbs(2), 1);
}

/// A target filling a 600-token prompt 200 rows a step: the last step's rows
/// whole, a slab's from `held` on (drafted_lazy_test.zig:158 Steps).
struct Steps {
    ring: Ring,
    held: Option<u64>,
    chunk_from: u64,
}

impl Backend for Steps {
    fn prefill(&mut self, _s: *mut Stream<'_>) -> Result<(), Error> {
        Ok(())
    }
    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        let written = self.ring.state.borrow().written;
        let whole = start >= self.chunk_from || self.held.is_some_and(|held| start >= held);
        if whole && start + u64::from(count) <= written {
            let st = self.ring.state.borrow();
            return Ok(Features {
                buffer: st.tokens.as_ptr() as u64,
                offset: start * 4,
                rows: count,
                row_bytes: 4,
                space: Space::Host,
                dtype: Dtype::U32,
                device: 0,
                ready: None,
                normalized: None,
            });
        }
        self.ring.features(s, taps, start, count)
    }
    fn prefill_step(&mut self, s: *mut Stream<'_>, _max_rows: u32) -> Result<Option<bool>, Error> {
        // Safety: the stream pointer is the live stream the stepped pass serves.
        let (fill_at, prompt_len) = unsafe {
            let x = &*s;
            (&x.fill_at, x.prompt_len)
        };
        let written = self.ring.state.borrow().written;
        self.chunk_from = written;
        let next = (written + 200).min(prompt_len as u64);
        self.ring.write(next);
        fill_at.store(next as u32, Ordering::Relaxed);
        Ok(Some(next != prompt_len as u64))
    }
    fn prompt_held(&mut self, _s: *mut Stream<'_>) -> Option<u64> {
        self.held
    }
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.ring.first(s, position)
    }
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.ring.queue(s, feed, position)
    }
    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.ring.read(handle)
    }
    fn verify(&mut self, w: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.ring.verify(w, out)
    }
    fn keep(&mut self, w: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.ring.keep(w, paths)
    }
    fn draft(&mut self, r: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.ring.draft(r)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.ring.release(s)
    }
    fn has_features(&self) -> bool {
        true
    }
    fn has_fill_step(&self) -> bool {
        true
    }
    fn reports_fill(&self) -> bool {
        true
    }
}

/// Absorb calls during the stepped prompt pass, a first round of `depth`'s,
/// and where its absorb starts (None: none) (drafted_lazy_test.zig:185
/// steppedRun).
fn stepped_run(held: Option<u64>, depth: u32) -> (u32, u32, Option<u64>, u32) {
    let ring = Ring::new();
    let all = ring.tokens();
    let prompt: Vec<u32> = all[..600].to_vec();
    let t = Steps {
        ring: ring.clone(),
        held,
        chunk_from: 0,
    };
    let shared = Shared::new(FakeDrafter::default());
    let fd = shared.inner();
    {
        let mut h = fd.borrow_mut();
        h.facts_mut().lazy_rows = OWED_MAX as u32;
        h.facts_mut().prompt_reach = 200;
    }
    let mut x = Drafted::init(Box::new(t), Box::new(shared)).unwrap();
    let mut s = Box::new(Stream::init(Spec {
        id: "steps",
        ..Spec::new("steps", &prompt, 8)
    }));
    // SAFETY: the boxed stream is live and unmoved for the pass.
    while let Some(true) = Backend::prefill_step(&mut x, &mut *s, 0).unwrap() {}
    let during = fd.borrow().absorbs;
    fd.borrow_mut().first_start = None;
    let request = DraftRequest {
        follow: &[],
        first: Some(Feed::Value(all[600])),
        rows: None,
        start: 600,
        position: 601,
        depth,
        ..DraftRequest::new(&mut *s, &[], 600, 601, depth)
    };
    Backend::draft(&mut x, &[request]).unwrap();
    let after = fd.borrow().absorbs - during;
    let first = fd.borrow().first_start;
    (during, after, first, ring.refused())
}

/// Upstream: `drafted_lazy_test.zig:200  test "lazy absorb: the prompt's reach
/// is absorbed before the first token, in one call where the target holds it"`.
#[test]
fn the_prompts_reach_is_absorbed_before_the_first_token_in_one_call_where_the_target_holds_it() {
    let slab = stepped_run(Some(599 - 200), 1); // a slab from the reach on: earlier chunks wait for the last chunk
    assert_eq!(slab.0, 1);
    assert_eq!(slab.2, Some(599)); // the first round absorbs the prompt's last row alone
    assert_eq!(slab.3, 0);
    let none = stepped_run(None, 1); // no slab: each chunk's rows in the reach at its pass
    assert_eq!(none.0, 2);
    assert_eq!(none.2, Some(599));
    assert_eq!(none.3, 0);
}

/// Upstream: `drafted_lazy_test.zig:213  test "lazy absorb: a first round of no
/// drafts absorbs nothing, the prompt's last row owed to the next hold"`.
#[test]
fn a_first_round_of_no_drafts_absorbs_nothing_the_prompts_last_row_owed_to_the_next_hold() {
    let plain = stepped_run(Some(599 - 200), 0);
    assert_eq!(plain.0, 1);
    assert_eq!(plain.1, 0);
    assert_eq!(plain.2, None);
}
