//! Suffix-match grafts (lanes/fill.zig) on the fake target: a shared round
//! that trims a grafted window stays exact, and the allocator keeps the
//! trunk's drafts before the grafts.
//!
//! Port of `zig/src/core/lanes/fill_test.zig` (140 lines; 3 walks).
//! Labelled adaptations: upstream's boxed `Engine`/`Stream`/`SuffixLookup`
//! rig becomes plain stack values (the engine borrows the fake and clock; the
//! stream keeps its boxed proposer), `Config::new`/`Model` replace
//! `Config.init`, and the fake's counters are its public fields. `Plan` gains
//! the port's extra default fields. No production `unsafe` is added in this
//! module: the only `unsafe` block is the existing `Engine::add_stream`
//! contract over a live stack `Stream` that outlives the engine loop.

use std::ffi::c_void;

use crate::backend::FixedClock;
use crate::config::{Config, Cost, Model};
use crate::engine::Engine;
use crate::fake::Fake;
use crate::proposer::{Params, SuffixLookup};
use crate::stream::{Reuse, Spec, Stream};
use crate::windows::{self, Kind, Plan};

const PROMPT: [u32; 20] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4];

/// The drafts the grafts follow: the head's, held by the target (no
/// proposer, as the Metal CLI's streams), or copies (`fill_test.zig:15`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Trunk {
    Held,
    Copied,
}

struct Run {
    replies: Vec<Vec<u32>>,
    reasons: Vec<crate::stream::Reason>,
    drafted: u64,
    branch_rows: u64,
    branch_kept: u64,
}

fn run(trunk: Trunk, drafts: bool, n: usize, prompt: &[u32]) -> Run {
    run_mode(trunk, drafts, n, prompt, false)
}

fn run_mode(trunk: Trunk, drafts: bool, n: usize, prompt: &[u32], resumed: bool) -> Run {
    let mut saved: Box<Vec<u32>> = Box::new(prompt[..5].to_vec());
    // the cost of each row, not the 32-row cap, is what makes the allocator
    // cut the held set's windows
    let costs: Vec<Cost> = (1..=16u32)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.8 * f64::from(w),
        })
        .collect();
    let head = drafts && trunk == Trunk::Held;
    // a copied trunk shares 4 rows a round, so the allocator cuts into it
    let rows: u32 = if trunk == Trunk::Held { 32 } else { 4 };
    let mut cfg = Config::new(
        &Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: head,
            speculate: head,
            speculate_early: false,
            drafts: 4,
            window_costs: &costs,
            mtp_step_ms: 0.5,
            hidden_rows: true,
            batch_rows: rows,
            max_streams: 8,
            draft_streams: true,
            ..Model::default()
        },
        16,
        15,
    )
    .expect("the test config");
    cfg.fill_lanes = 9; // the Metal CLI's --lanes 8
    // the reply repeats from its first token, so suffix matches find branches;
    // the head ranks its held chain
    let mut target = Fake::new();
    target.cycle_after = Some(0);
    target.probe_prompt = prompt.len();
    target.ranked = true;
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    let mut streams: Vec<Stream<'_>> = Vec::with_capacity(n);
    for _ in 0..n {
        let proposer = if trunk == Trunk::Copied {
            Some(Box::new(
                SuffixLookup::new(Params {
                    min_match: 4,
                    ..Params::default()
                })
                .expect("the suffix lookup"),
            ) as Box<dyn crate::proposer::Proposer>)
        } else {
            None
        };
        let spec = Spec {
            id: "s",
            prompt,
            max_new: 120,
            eos: &[96],
            drafts,
            proposer,
            reuse: if resumed {
                Reuse {
                    saved: &mut *saved as *mut Vec<u32> as *mut c_void,
                    at: 5,
                    ..Reuse::default()
                }
            } else {
                Reuse::default()
            },
            ..Spec::new("s", prompt, 120)
        };
        streams.push(Stream::init(spec));
    }
    for s in streams.iter_mut() {
        let sp: *mut Stream<'_> = s;
        // Safety: the stack stream is live and unmoved until after the engine
        // loop below releases it (crate invariant 2).
        unsafe { engine.add_stream(sp).expect("the stream opens") };
    }
    while engine.active_count() > 0 {
        engine.step().expect("the round runs");
    }
    let mut out = Run {
        replies: Vec::with_capacity(n),
        reasons: Vec::with_capacity(n),
        drafted: 0,
        branch_rows: 0,
        branch_kept: 0,
    };
    for s in &streams {
        out.replies.push(s.emitted().to_vec());
        out.reasons.push(s.reason);
        if resumed {
            assert_eq!(5, s.cached);
        }
        out.drafted += s.drafted;
        out.branch_rows += s.branch_rows;
        out.branch_kept += s.branch_accepted;
    }
    out
}

/// Upstream: `fill_test.zig:93  test "a shared round that trims a window
/// with suffix-match grafts replies as the one-token decode"`.
#[test]
fn a_shared_round_that_trims_a_window_with_suffix_match_grafts_replies_as_the_one_token_decode() {
    for trunk in [Trunk::Held, Trunk::Copied] {
        let want = run(trunk, false, 1, &PROMPT);
        let got = run(trunk, true, 2, &PROMPT);
        assert!(
            got.branch_kept > 0
                && got.branch_kept <= got.branch_rows
                && got.branch_rows <= got.drafted
        );
        for (r, why) in got.replies.iter().zip(got.reasons.iter()) {
            assert_eq!(&want.replies[0], r);
            assert_eq!(want.reasons[0], *why);
        }
    }
}

/// Upstream: `fill_test.zig:107  test "allocate keeps a grafted window's
/// first drafts at every count, the trunk's before the grafts"`.
#[test]
fn allocate_keeps_a_grafted_windows_first_drafts_at_every_count_the_trunks_before_the_grafts() {
    // flat costs, so a round fills its batch rows and the window's count is
    // batch_rows - 1
    let costs: Vec<Cost> = (1..=16u32).map(|w| Cost { width: w, ms: 5.0 }).collect();
    struct Window {
        kind: Kind,
        held: u32,
        tokens: &'static [u32],
        parents: &'static [i32],
    }
    let windows = [
        // three held drafts, then grafts: one after the last held draft, one
        // off the first held draft and its child
        Window {
            kind: Kind::Head,
            held: 3,
            tokens: &[7, 8, 9],
            parents: &[-1, 0, 1, 2, 0, 4],
        },
        // three copied drafts, then grafts past their end: one after the
        // last, its child and that child's sibling
        Window {
            kind: Kind::Copy,
            held: 0,
            tokens: &[4, 1, 5, 7, 8, 9],
            parents: &[-1, 0, 1, 2, 3, 3],
        },
    ];
    for t in &windows {
        for c in 0..1 + t.parents.len() {
            let cfg = Config::new(
                &Model {
                    exact_width: 16,
                    gpu_tokens: true,
                    mtp: true,
                    speculate: true,
                    speculate_early: false,
                    drafts: 4,
                    window_costs: &costs,
                    mtp_step_ms: 0.5,
                    hidden_rows: true,
                    batch_rows: (c + 1) as u32,
                    max_streams: 8,
                    draft_streams: true,
                    ..Model::default()
                },
                16,
                15,
            )
            .expect("the test config");
            let mut target = Fake::new();
            let mut clock = FixedClock::default();
            let mut engine = Engine::init(&cfg, &mut target, &mut clock);
            let mut s = Stream::init(Spec::new("s", &[3, 1, 4], 64));
            let sp: *mut Stream<'_> = &mut s;
            let mut plans = [Plan {
                stream: sp,
                position: 3,
                kind: t.kind,
                held: t.held,
                cost_probe_rows: None,
                probe_rows: None,
                tokens: t.tokens,
                forced: &[],
                parents: Some(t.parents),
                branch_from: 4,
                tried: true,
                recalled: false,
                lanes: None,
                masks: &[],
                context_copy: false,
                copy_trusted: false,
                deferred_copy: &[],
                grammar_from: 0,
                graft_recalled: &[],
            }];
            windows::allocate(&mut engine, &mut plans).expect("the window allocates");
            let p = plans[0];
            assert_eq!(c, p.count());
            assert_eq!(t.held.min(c as u32), p.held);
            let kept = c - t.held.min(c as u32) as usize;
            assert_eq!(&t.tokens[..kept], p.tokens);
            if c == 0 {
                assert!(p.parents.is_none());
            } else {
                assert_eq!(&t.parents[..c], p.parents.expect("parents"));
            }
            assert_eq!(if c > 3 { 4 } else { 0 }, p.branch_from);
        }
    }
}

/// Upstream: `fill_test.zig:125  test "grafted replies: resumed and fresh
/// solo and neighbors equal plain"`.
#[test]
fn grafted_replies_resumed_and_fresh_solo_and_neighbors_equal_plain() {
    for trunk in [Trunk::Held, Trunk::Copied] {
        let plain = run(trunk, false, 1, &PROMPT);
        for resumed in [false, true] {
            for neighbors in [1usize, 2, 4] {
                let got = run_mode(trunk, true, neighbors, &PROMPT, resumed);
                for (reply, reason) in got.replies.iter().zip(got.reasons.iter()) {
                    assert_eq!(&plain.replies[0], reply);
                    assert_eq!(plain.reasons[0], *reason);
                }
            }
        }
    }
}
