//! Plain cross-stream sharing has its own capability, without widening a
//! stream's verification window.
//!
//! Port of `zig/src/core/lanes/plain_streams_test.zig` (100 lines; 2 walks).
//! Labelled adaptations: upstream's static `Watch` vtable hook becomes a
//! `Watch` `Backend` wrapper around `&mut Fake` sharing an
//! `Rc<RefCell<WatchState>>`; `Config::new` replaces `Config.init`; the
//! `Model` fields left to upstream defaults use the port's matching defaults.

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_engine::Sampling;
use tensorfold_lanes::Error;
use tensorfold_lanes::backend::{
    Alternative, Backend, DraftRequest, Features, Feed, FixedClock, Verified, Window,
};
use tensorfold_lanes::config::{Config, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Held, Spec, Stream};

const PROMPT: [u32; 7] = [1, 5, 9, 2, 8, 3, 7];

#[derive(Default)]
struct WatchState {
    widest: usize,
    queues: usize,
    drafts_calls: usize,
}

struct Watch<'a> {
    target: &'a mut Fake,
    state: Rc<RefCell<WatchState>>,
}

impl Backend for Watch<'_> {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.target.prefill(s)
    }
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.target.first(s, position)
    }
    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.target.first_masked(s, position, mask)
    }
    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<tensorfold_engine::LogprobRow, Error> {
        self.target.first_row(s)
    }
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.state.borrow_mut().queues += 1;
        self.target.queue(s, feed, position)
    }
    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.target.read(handle)
    }
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        {
            let mut st = self.state.borrow_mut();
            st.widest = st.widest.max(windows.len());
            for w in windows {
                assert_eq!(w.rows(), 1);
            }
        }
        self.target.verify(windows, out)
    }
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.target.keep(windows, paths)
    }
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.state.borrow_mut().drafts_calls += 1;
        self.target.draft(requests)
    }
    fn proposal_draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.target.proposal_draft(requests)
    }
    fn clear_proposals(&mut self, s: *mut Stream<'_>) {
        self.target.clear_proposals(s);
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.target.release(s);
    }
    fn prefill_step(&mut self, s: *mut Stream<'_>, max_rows: u32) -> Result<Option<bool>, Error> {
        self.target.prefill_step(s, max_rows)
    }
    fn cancel_prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.target.cancel_prefill(s)
    }
    fn prefill_many(&mut self, ss: &[*mut Stream<'_>]) -> Result<bool, Error> {
        self.target.prefill_many(ss)
    }
    fn many_rows(&self) -> u32 {
        self.target.many_rows()
    }
    fn held_drafts(&mut self, s: *mut Stream<'_>, out: &mut [&mut [u32]]) -> Result<bool, Error> {
        self.target.held_drafts(s, out)
    }
    fn alternatives(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [Alternative],
    ) -> Result<usize, Error> {
        self.target.alternatives(s, out)
    }
    fn tree(&mut self, s: *mut Stream<'_>) -> Result<Option<Held>, Error> {
        self.target.tree(s)
    }
    fn probabilities(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        self.target.probabilities(s, out)
    }
    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        self.target.features(s, taps, start, count)
    }
    fn prepare_features(&mut self, taps: &[u32]) -> Result<(), Error> {
        self.target.prepare_features(taps)
    }
    fn prompt_held(&mut self, s: *mut Stream<'_>) -> Option<u64> {
        self.target.prompt_held(s)
    }
    fn has_prepare_features(&self) -> bool {
        self.target.has_prepare_features()
    }
    fn has_features(&self) -> bool {
        self.target.has_features()
    }
    fn has_cancel_prefill(&self) -> bool {
        self.target.has_cancel_prefill()
    }
    fn has_prefill_many(&self) -> bool {
        self.target.has_prefill_many()
    }
    fn has_draft_capacity(&self) -> bool {
        self.target.has_draft_capacity()
    }
    fn has_proposal_draft(&self) -> bool {
        self.target.has_proposal_draft()
    }
    fn has_unspeculate(&self) -> bool {
        self.target.has_unspeculate()
    }
    fn has_probabilities(&self) -> bool {
        self.target.has_probabilities()
    }
    fn has_tree(&self) -> bool {
        self.target.has_tree()
    }
    fn has_alternatives(&self) -> bool {
        self.target.has_alternatives()
    }
    fn has_first_row(&self) -> bool {
        self.target.has_first_row()
    }
    fn has_first_masked(&self) -> bool {
        self.target.has_first_masked()
    }
    fn has_held(&self) -> bool {
        self.target.has_held()
    }
    fn has_fill_step(&self) -> bool {
        self.target.has_fill_step()
    }
    fn chunk_invariant(&self) -> bool {
        self.target.chunk_invariant()
    }
    fn reports_fill(&self) -> bool {
        self.target.reports_fill()
    }
    fn first_before_draft(&self) -> bool {
        self.target.first_before_draft()
    }
    fn defer_lone_draft(&self) -> bool {
        self.target.defer_lone_draft()
    }
    fn keep_full_lone(&self) -> bool {
        self.target.keep_full_lone()
    }
    fn penalties(&self) -> bool {
        self.target.penalties()
    }
    fn warm_images(&self) -> bool {
        self.target.warm_images()
    }
}

struct RunResult {
    tokens: [[u32; 32]; 4],
    widest: usize,
    queues: usize,
}

/// Upstream: `plain_streams_test.zig:29  fn run`.
fn run(
    n: usize,
    sharing: bool,
    sampled: bool,
    drafts: bool,
    staggered: bool,
) -> Result<RunResult, Error> {
    let mut clock = FixedClock::default();
    let mut target = Fake::new();
    let state = Rc::new(RefCell::new(WatchState::default()));
    let mut watch = Watch {
        target: &mut target,
        state: Rc::clone(&state),
    };
    let cfg = Config::new(
        &Model {
            plain_share: sharing,
            gpu_tokens: true,
            hidden_rows: true,
            batch_rows: 4,
            max_streams: 4,
            ..Model::default()
        },
        16,
        15,
    )?;
    let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
    for i in 0..n {
        let mut spec = Spec::new("plain", &PROMPT[..3 + i], 32);
        spec.drafts = drafts;
        spec.sampling = if sampled {
            Some(Sampling {
                seed: 7 + i as u64,
                temperature: 0.7,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.0,
            })
        } else {
            None
        };
        streams.push(Box::new(Stream::init(spec)));
    }
    let mut result = RunResult {
        tokens: [[0u32; 32]; 4],
        widest: 0,
        queues: 0,
    };
    let drafted;
    {
        let mut engine = Engine::init(&cfg, &mut watch, &mut clock);
        for (i, s) in streams.iter_mut().take(n).enumerate() {
            // SAFETY: boxed, unmoved streams alive until the engine releases them.
            unsafe { engine.add_stream(&mut **s) }.unwrap();
            if staggered && i == 0 {
                for _ in 0..4 {
                    engine.step()?;
                }
            }
        }
        let mut steps: usize = 0;
        while engine.active_count() > 0 {
            steps += 1;
            if steps > 256 {
                return Err(Error::ContextTooLong);
            }
            engine.step()?;
        }
        result.widest = state.borrow().widest;
        result.queues = state.borrow().queues;
        for (i, s) in streams.iter().enumerate() {
            assert_eq!(s.emitted().len(), 32);
            result.tokens[i].copy_from_slice(s.emitted());
        }
        drafted = engine.drafted;
        drop(engine);
    }
    assert_eq!(state.borrow().drafts_calls, 0);
    assert_eq!(drafted, 0);
    Ok(result)
}

/// Upstream: `plain_streams_test.zig:66  test "plain sharing: width one may
/// share streams without increasing drafts or copies"`.
#[test]
fn plain_sharing_width_one_may_share_streams_without_increasing_drafts_or_copies() {
    let c = Config::new(
        &Model {
            plain_share: true,
            gpu_tokens: true,
            hidden_rows: true,
            batch_rows: 4,
            max_streams: 4,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    assert!(c.family_streams && c.pipelined);
    assert_eq!(c.batch_streams, 4);
    assert_eq!(c.family_width, 1);
    assert_eq!(c.base_width, 1);
    assert_eq!(c.max_copy, 0);
    assert_eq!(c.most_drafts, 0);
    assert!(!c.family_mtp);
    for m in [
        Model {
            hidden_rows: true,
            ..Model::default()
        },
        Model {
            plain_share: true,
            ..Model::default()
        },
        Model {
            plain_share: true,
            hidden_rows: true,
            streams_exact: false,
            ..Model::default()
        },
    ] {
        let off = Config::new(&m, 16, 15).unwrap();
        assert!(!off.family_streams);
        assert_eq!(off.batch_streams, 1);
    }
}

/// Upstream: `plain_streams_test.zig:84  test "plain sharing: synchronous
/// streams equal pipelined solo and keep the lone path"`.
#[test]
fn plain_sharing_synchronous_streams_equal_pipelined_solo_and_keep_the_lone_path() {
    for sampled in [false, true] {
        for drafts in [false, true] {
            for n in [1usize, 2, 3, 4] {
                for staggered in [false, true] {
                    let before = run(n, false, sampled, drafts, staggered).unwrap();
                    let after = run(n, true, sampled, drafts, staggered).unwrap();
                    for i in 0..n {
                        assert_eq!(&before.tokens[i], &after.tokens[i]);
                    }
                    if n > 1 {
                        assert_eq!(after.widest, n);
                    } else {
                        assert_eq!(after.widest, 0);
                        assert_eq!(before.queues, after.queues);
                    }
                }
            }
        }
    }
}
