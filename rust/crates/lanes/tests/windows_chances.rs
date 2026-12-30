//! windows.allocate's shared-round commit of a stream's cached draft chances
//! and their cut marker, per window kind.
//!
//! Port of `zig/src/core/lanes/windows_chances_test.zig` (224 lines; 10
//! walks). Labelled adaptations: upstream copies the fake's vtable and swaps
//! its `probabilities` hook per round; the port wraps the fake in a `Hooked`
//! `Backend` whose `has_probabilities` stands and dispatches one of four hook
//! kinds; `error.NoDraftProbabilities` is the port's
//! `Error::Backend("NoDraftProbabilities")`; plan token slices are `'static`
//! arrays as `windows::Plan` requires.

use tensorfold_lanes::Error;
use tensorfold_lanes::backend::{Backend, DraftRequest, Feed, FixedClock, Verified, Window};
use tensorfold_lanes::config::{Config, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::windows::{self, Kind, Plan};

const CHAIN: [f64; 3] = [0.9, 0.8, 0.7];
const PREFIX: [f64; 2] = [0.9, 0.8];
const EARLIER: [f64; 2] = [0.25, 0.2];

const T2: [u32; 2] = [11, 12];
const T3: [u32; 3] = [11, 12, 13];
const T5: [u32; 5] = [11, 12, 13, 14, 15];
const PROMPT: [u32; 3] = [7, 13, 29];

/// The four chances hooks (windows_chances_test.zig:23-52).
#[derive(Clone, Copy)]
enum Hook {
    /// A three-draft head's chances, marking the third as the first one a cut
    /// left unmeasured.
    Chain,
    /// Five cumulative chances whose mark sits past the confidence prefix, so
    /// the commit has to clamp it.
    Deep,
    /// A head that marks its cut and then fails, as a partially read logits
    /// buffer does.
    MarkThenFail,
    /// A head with no chances to give, which a confidence floor turns into a
    /// refusal.
    NoChances,
}

struct Hooked {
    target: Fake,
    hook: Hook,
}

impl Backend for Hooked {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.target.prefill(s)
    }
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.target.first(s, position)
    }
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.target.queue(s, feed, position)
    }
    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.target.read(handle)
    }
    fn verify(&mut self, w: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.target.verify(w, out)
    }
    fn keep(&mut self, w: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.target.keep(w, paths)
    }
    fn draft(&mut self, r: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.target.draft(r)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.target.release(s)
    }
    fn has_probabilities(&self) -> bool {
        true
    }
    fn probabilities(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        match self.hook {
            Hook::Chain => {
                if out.len() != CHAIN.len() {
                    return Ok(false);
                }
                out.copy_from_slice(&CHAIN);
                // SAFETY: the plan's stream pointer, live under the crate invariants.
                unsafe { (*s).draft_chances_cut = Some(2) };
                Ok(true)
            }
            Hook::Deep => {
                let all = [0.9, 0.8, 0.4, 0.3, 0.2];
                if out.len() != all.len() {
                    return Ok(false);
                }
                out.copy_from_slice(&all);
                // SAFETY: as above.
                unsafe { (*s).draft_chances_cut = Some(5) };
                Ok(true)
            }
            Hook::MarkThenFail => {
                // SAFETY: as above.
                unsafe { (*s).draft_chances_cut = Some(3) };
                Err(Error::Backend("NoDraftProbabilities".into()))
            }
            Hook::NoChances => Ok(false),
        }
    }
}

/// The shared-round model: the head prices its drafts and their prices are
/// committed per stream (windows_chances_test.zig:68 shared_model).
fn shared_model() -> Model<'static> {
    Model {
        exact_width: 32,
        drafts: 5,
        batch_rows: 32,
        allocate_shared_drafts: true,
        draft_probabilities: true,
        ..Model::default()
    }
}

fn plan<'s>(
    stream: *mut Stream<'s>,
    position: u64,
    kind: Kind,
    tokens: &'static [u32],
    forced: &'static [u32],
    context_copy: bool,
) -> Plan<'s> {
    Plan {
        stream,
        position,
        kind,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens,
        forced,
        parents: None,
        branch_from: 0,
        tried: false,
        recalled: false,
        lanes: None,
        masks: &[],
        context_copy,
        copy_trusted: false,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[],
    }
}

struct Outcome {
    chances: Vec<f64>,
    cut: Option<usize>,
    result: Result<(), Error>,
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    model: &Model<'static>,
    max_draft: u32,
    hook: Hook,
    position: u64,
    kind: Kind,
    tokens: &'static [u32],
    forced: &'static [u32],
    context_copy: bool,
) -> Outcome {
    let cfg = Config::new(model, 32, max_draft).unwrap();
    let mut target = Hooked {
        target: Fake::new(),
        hook,
    };
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    let mut s = Box::new(Stream::init(Spec::new("s", &PROMPT, 64)));
    // headStream: a stream's earlier prices and marker (windows_chances_test.zig:72)
    s.draft_chances.extend_from_slice(&EARLIER);
    s.draft_chances_cut = Some(1);
    let mut plans = [plan(&mut *s, position, kind, tokens, forced, context_copy)];
    let result = windows::allocate(&mut engine, &mut plans);
    Outcome {
        chances: s.draft_chances.clone(),
        cut: s.draft_chances_cut,
        result,
    }
}

fn no_probabilities(r: &Result<(), Error>) -> bool {
    matches!(r, Err(Error::Backend(message)) if message == "NoDraftProbabilities")
}

/// Upstream: `windows_chances_test.zig:81  test "cached draft cuts: a head round
/// commits the head's chances and its marked cut"`.
#[test]
fn a_head_round_commits_the_heads_chances_and_its_marked_cut() {
    let o = run_case(
        &shared_model(),
        5,
        Hook::Chain,
        3,
        Kind::Head,
        &T3,
        &[],
        false,
    );
    o.result.unwrap();
    assert_eq!(o.chances, CHAIN);
    assert_eq!(o.cut, Some(2));
}

/// Upstream: `windows_chances_test.zig:96  test "cached draft cuts: a
/// confidence prefix commits its rows and clamps the marker to them"`.
#[test]
fn a_confidence_prefix_commits_its_rows_and_clamps_the_marker_to_them() {
    let mut m = shared_model();
    m.draft_confidence = Some(0.5); // keeps 0.9 and 0.8, so the head's mark of 5 is past what was committed
    let o = run_case(&m, 5, Hook::Deep, 5, Kind::Head, &T5, &[], false);
    o.result.unwrap();
    assert_eq!(o.chances, PREFIX);
    assert_eq!(o.cut, Some(2));
}

/// Upstream: `windows_chances_test.zig:111  test "cached draft cuts: a forced
/// round keeps the previous chances and marker"`.
#[test]
fn a_forced_round_keeps_the_previous_chances_and_marker() {
    let o = run_case(
        &shared_model(),
        5,
        Hook::Chain,
        2,
        Kind::Forced,
        &T2,
        &T2,
        false,
    );
    o.result.unwrap();
    assert_eq!(o.chances, EARLIER);
    assert_eq!(o.cut, Some(1));
}

/// Upstream: `windows_chances_test.zig:126  test "cached draft cuts: an empty
/// round keeps the previous chances and marker"`.
#[test]
fn an_empty_round_keeps_the_previous_chances_and_marker() {
    let o = run_case(
        &shared_model(),
        5,
        Hook::Chain,
        1,
        Kind::None,
        &[],
        &[],
        false,
    );
    o.result.unwrap();
    assert_eq!(o.chances, EARLIER);
    assert_eq!(o.cut, Some(1));
}

/// Upstream: `windows_chances_test.zig:140  test "cached draft cuts: a grafted
/// round is no head, so it keeps the previous chances and marker"`.
#[test]
fn a_grafted_round_is_no_head_so_it_keeps_the_previous_chances_and_marker() {
    let o = run_case(
        &shared_model(),
        5,
        Hook::Chain,
        3,
        Kind::Fill,
        &T3,
        &[],
        false,
    );
    o.result.unwrap();
    assert_eq!(o.chances, EARLIER);
    assert_eq!(o.cut, Some(1));
}

/// Upstream: `windows_chances_test.zig:154  test "cached draft cuts: a head
/// with no priced rows keeps the previous chances and marker"`.
#[test]
fn a_head_with_no_priced_rows_keeps_the_previous_chances_and_marker() {
    let mut m = shared_model();
    m.draft_confidence = Some(0.5);
    // most_drafts 0: the confidence prefix keeps nothing for this head
    let o = run_case(&m, 0, Hook::Chain, 3, Kind::Head, &T3, &[], false);
    o.result.unwrap();
    assert_eq!(o.chances, EARLIER);
    assert_eq!(o.cut, Some(1));
}

/// Upstream: `windows_chances_test.zig:169  test "cached draft cuts: a copy
/// round clears both the chances and the marker"`.
#[test]
fn a_copy_round_clears_both_the_chances_and_the_marker() {
    let o = run_case(
        &shared_model(),
        5,
        Hook::Chain,
        2,
        Kind::Copy,
        &T2,
        &[],
        false,
    );
    o.result.unwrap();
    assert!(o.chances.is_empty());
    assert_eq!(o.cut, None);
}

/// Upstream: `windows_chances_test.zig:183  test "cached draft cuts: a context
/// copy clears both the chances and the marker"`.
#[test]
fn a_context_copy_clears_both_the_chances_and_the_marker() {
    let o = run_case(
        &shared_model(),
        5,
        Hook::Chain,
        3,
        Kind::Head,
        &T3,
        &[],
        true,
    );
    o.result.unwrap();
    assert!(o.chances.is_empty());
    assert_eq!(o.cut, None);
}

/// Upstream: `windows_chances_test.zig:197  test "cached draft cuts: a failing
/// chances hook restores the previous marker"`.
#[test]
fn a_failing_chances_hook_restores_the_previous_marker() {
    let o = run_case(
        &shared_model(),
        5,
        Hook::MarkThenFail,
        3,
        Kind::Head,
        &T3,
        &[],
        false,
    );
    assert!(no_probabilities(&o.result));
    assert_eq!(o.chances, EARLIER);
    assert_eq!(o.cut, Some(1));
}

/// Upstream: `windows_chances_test.zig:213  test "cached draft cuts: a head
/// without chances under a floor restores the previous marker"`.
#[test]
fn a_head_without_chances_under_a_floor_restores_the_previous_marker() {
    let mut m = shared_model();
    m.draft_confidence = Some(0.5);
    let o = run_case(&m, 5, Hook::NoChances, 3, Kind::Head, &T3, &[], false);
    assert!(no_probabilities(&o.result));
    assert_eq!(o.chances, EARLIER);
    assert_eq!(o.cut, Some(1));
}
