//! The family trim path must keep the same held prefixes and graft metadata as
//! the common allocator.
//!
//! Port of `zig/src/core/lanes/fill_trim_test.zig` (70 lines; 2 walks).
//! Labelled adaptations: the pointer-vtable `Policy` becomes the `Trim` trait
//! and the plan's arena slices are `'static` arrays; `Model`/`Config::new`
//! replace `Config.init`.

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::trim::{Choice, Commit, Trim, Window};
use tensorfold_lanes::windows::{self, Kind, Plan};
use tensorfold_lanes::Error;

struct Policy {
    count: u32,
    nodes: Option<Vec<u32>>,
}

impl Trim for Policy {
    fn choose(
        &mut self,
        _windows: &[Window],
        _alone: bool,
        out: &mut [Choice],
    ) -> Result<(), Error> {
        for o in out.iter_mut() {
            *o = Choice {
                count: self.count,
                nodes: self.nodes.clone(),
            };
        }
        Ok(())
    }

    fn commit(&mut self, _c: Commit<'_>) -> Result<(), Error> {
        Ok(())
    }
}

static PARENTS: [i32; 6] = [-1, 0, 1, 2, 0, 4];
static TOKENS: [u32; 6] = [4, 1, 5, 7, 8, 9];
static GRAFTS: [bool; 3] = [false, true, false];

fn config() -> Config {
    Config::new(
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
    .unwrap()
}

/// Upstream: `fill_trim_test.zig:22  test "graft trim: family prefix policies
/// keep held and host trees at every count including zero"`.
#[test]
fn graft_trim_family_prefix_policies_keep_held_and_host_trees_at_every_count_including_zero() {
    let cfg = config();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    let mut s = Stream::init(Spec::new("trim", &[3, 1, 4], 64));
    s.pending = Some(4);
    for held in [3u32, 0] {
        for count in [1u32, 2, 3, 4, 5, 6, 0] {
            engine.trim = Some(Box::new(Policy {
                count,
                nodes: None,
            }));
            let mut plans = [Plan {
                stream: &mut s as *mut Stream<'_>,
                position: 3,
                kind: Kind::Head,
                held,
                cost_probe_rows: None,
                probe_rows: None,
                tokens: &TOKENS[held as usize..],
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
            assert_eq!(count as usize, p.count());
            assert_eq!(held.min(count), p.held);
            let kept = count - held.min(count);
            assert_eq!(
                &TOKENS[held as usize..held as usize + kept as usize],
                p.tokens
            );
            if count > 0 {
                assert_eq!(&PARENTS[..count as usize], p.parents.unwrap());
            }
            assert_eq!(if count >= 4 { 4 } else { 0 }, p.branch_from);
            assert!(p.tried);
            let built = windows::build(&mut engine, &p, false).unwrap();
            assert_eq!(count as usize + 1, built.rows());
        }
    }
}

/// Upstream: `fill_trim_test.zig:51  test "graft trim: node selection
/// reindexes the first graft and Recall flags"`.
#[test]
fn graft_trim_node_selection_reindexes_the_first_graft_and_recall_flags() {
    let cfg = config();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    let mut s = Stream::init(Spec::new("selected", &[3, 1, 4], 64));
    engine.trim = Some(Box::new(Policy {
        count: 3,
        nodes: Some(vec![0, 4, 5]),
    }));
    let mut plans = [Plan {
        stream: &mut s as *mut Stream<'_>,
        position: 3,
        kind: Kind::Head,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens: &TOKENS,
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
        graft_recalled: &GRAFTS,
    }];
    windows::allocate(&mut engine, &mut plans).unwrap();
    let p = plans[0];
    assert_eq!(&[4u32, 8, 9], p.tokens);
    assert_eq!(2, p.branch_from);
    assert_eq!(&[true, false], p.graft_recalled);
    assert!(p.recall_row(2) && !p.recall_row(3));
}
