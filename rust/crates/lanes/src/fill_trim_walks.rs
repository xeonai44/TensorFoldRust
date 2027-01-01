//! Graft trim walks: a family row policy's choices keep held prefixes and
//! graft metadata through the common allocator and build path.
//!
//! Mirrors `zig/src/core/lanes/fill_trim_test.zig` (70 lines, 2 walks).
//! Test-only. Labelled adaptations: the upstream `trim.Trim` pointer vtable is
//! the port's `Trim` trait with `Box`, and the dynamic `tokens[held..]` slice
//! is selected from static literals because `Plan::tokens` is `&'static`.

use crate::Error;
use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::engine::Engine;
use crate::fake::Fake;
use crate::stream::{Spec, Stream};
use crate::trim::{Choice, Commit, Trim, Window as TrimWindow};
use crate::windows::{self, Kind, Plan};

struct Policy {
    count: u32,
    nodes: Option<Vec<u32>>,
}

impl Trim for Policy {
    fn choose(
        &mut self,
        _windows: &[TrimWindow],
        _alone: bool,
        out: &mut [Choice],
    ) -> Result<(), Error> {
        for o in out {
            o.count = self.count;
            o.nodes = self.nodes.clone();
        }
        Ok(())
    }

    fn commit(&mut self, _c: Commit<'_>) -> Result<(), Error> {
        Ok(())
    }
}

fn engine_setup() -> (Config, Fake, FixedClock) {
    let cfg = Config::new(
        &Model {
            exact_width: 16,
            mtp: true,
            drafts: 6,
            hidden_rows: true,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    (cfg, Fake::new(), FixedClock::default())
}

/// Mirrors `fill_trim_test.zig:22` test "graft trim: family prefix policies
/// keep held and host trees at every count including zero".
#[test]
fn family_prefix_policies_keep_held_and_host_trees_at_every_count() {
    let (cfg, mut target, mut clock) = engine_setup();
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    let mut s = Stream::init(Spec::new("trim", &[3, 1, 4], 64));
    s.pending = Some(4);
    const TOKENS: [u32; 6] = [4, 1, 5, 7, 8, 9];
    const PARENTS: [i32; 6] = [-1, 0, 1, 2, 0, 4];
    for held in [3u32, 0] {
        for count in [1usize, 2, 3, 4, 5, 6, 0] {
            engine.trim = Some(Box::new(Policy {
                count: count as u32,
                nodes: None,
            }));
            let tokens: &'static [u32] = if held == 3 {
                &[7, 8, 9]
            } else {
                &[4, 1, 5, 7, 8, 9]
            };
            let stream = &mut s as *mut Stream;
            let mut plans = [Plan {
                stream,
                position: 3,
                kind: Kind::Head,
                held,
                cost_probe_rows: None,
                probe_rows: None,
                tokens,
                forced: &[],
                parents: Some(&PARENTS),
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
            windows::allocate(&mut engine, &mut plans).unwrap();
            let p = plans[0];
            let kept = (count as u32).min(held) as usize;
            assert_eq!(p.count(), count);
            assert_eq!(p.held as usize, kept);
            assert_eq!(
                p.tokens,
                &TOKENS[held as usize..held as usize + count - kept]
            );
            if count > 0 {
                assert_eq!(p.parents.unwrap(), &PARENTS[..count]);
            }
            assert_eq!(p.branch_from, if count >= 4 { 4 } else { 0 });
            assert!(p.tried);
            let built = windows::build(&mut engine, &p, false).unwrap();
            assert_eq!(built.rows(), count + 1);
        }
    }
}

/// Mirrors `fill_trim_test.zig:51` test "graft trim: node selection reindexes
/// the first graft and Recall flags".
#[test]
fn node_selection_reindexes_the_first_graft_and_recall_flags() {
    let (cfg, mut target, mut clock) = engine_setup();
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    let mut s = Stream::init(Spec::new("selected", &[3, 1, 4], 64));
    engine.trim = Some(Box::new(Policy {
        count: 3,
        nodes: Some(vec![0, 4, 5]),
    }));
    const PARENTS: [i32; 6] = [-1, 0, 1, 2, 0, 4];
    let stream = &mut s as *mut Stream;
    let mut plans = [Plan {
        stream,
        position: 3,
        kind: Kind::Head,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens: &[4, 1, 5, 7, 8, 9],
        forced: &[],
        parents: Some(&PARENTS),
        branch_from: 4,
        tried: true,
        recalled: false,
        lanes: None,
        masks: &[],
        context_copy: false,
        copy_trusted: false,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[false, true, false],
    }];
    windows::allocate(&mut engine, &mut plans).unwrap();
    let p = plans[0];
    assert_eq!(p.tokens, &[4, 8, 9]);
    assert_eq!(p.branch_from, 2);
    assert_eq!(p.graft_recalled, &[true, false]);
    assert!(p.recall_row(2) && !p.recall_row(3));
}
