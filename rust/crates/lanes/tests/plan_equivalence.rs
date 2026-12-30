//! Bounded planner decisions and tree prefixes compared with the exact
//! preceding traversal.
//!
//! Port of `zig/src/core/lanes/plan_equivalence_test.zig` (160 lines; 5
//! walks) with the frozen helper `plan_before_test.zig` rebuilt in
//! `pricing_support/plan_before.rs`. Mirrored walks: `:35` exhaustive small
//! rank-depth odds and every bounded shape, `:74` full widths / observations /
//! rates / corrections / exceptional prices, and `:127` every rank-ordered
//! three-node tree. `:111` one-traversal allocation work is mirrored in the
//! separate `plan_equivalence_alloc.rs` binary with a counting global
//! allocator. `:107` selected ownership releases every allocation on failure
//! has no Rust analogue: `Vec` allocation aborts on OOM and the planner is
//! infallible (`Pick` owns its `Shape`), so it is excluded and labelled.
//!
//! Labelled adaptations: upstream writes `odds.took[depth][rank]` directly;
//! the port calls the `#[doc(hidden)]` `Odds::set_took_for_test` seam (seen
//! fixed at 1, matching `Odds.init(zeros, 1)`). Tables are built with public
//! `Table::put` instead of borrowing a Zig slot array. The `FailingAllocator`
//! and `checkAllAllocationFailures` allocator parameters are absent.

mod pricing_support;

use pricing_support::plan_before;
use tensorfold_lanes::plan_lanes::{self, Costs, Grafts, Measured, Pick, SIZES};
use tensorfold_lanes::shape::{self, Odds, Shape};
use tensorfold_lanes::table::Table;

fn same_shape(want: &Shape, got: &Shape) {
    assert_eq!(want.parents, got.parents);
    assert_eq!(want.ranks, got.ranks);
    assert_eq!(want.depths, got.depths);
    assert_eq!(want.expected.to_bits(), got.expected.to_bits());
}

fn same_pick(want: &Pick, got: &Pick) {
    assert_eq!(want.choice, got.choice);
    assert_eq!(want.depth, got.depth);
    assert_eq!(want.grafts, got.grafts);
    assert_eq!(want.expected.to_bits(), got.expected.to_bits());
    assert_eq!(want.tree.is_some(), got.tree.is_some());
    if let (Some(w), Some(g)) = (&want.tree, &got.tree) {
        same_shape(w, g);
    }
}

fn compare(o: Odds, cost: &Costs<'_>, cap: u32, depth: usize, grafts: Option<Grafts>, wider: bool) {
    let want = plan_before::pick(o, cost, cap, depth, grafts, wider);
    let got = plan_lanes::pick(&o, cost, cap, depth, grafts, wider);
    same_pick(&want, &got);
}

/// Upstream: `plan_equivalence_test.zig:35  test "planner equivalence:
/// exhaustive small rank-depth odds and every resulting bounded shape"`.
#[test]
fn exhaustive_small_rank_depth_odds_and_every_resulting_bounded_shape() {
    let mut checked: usize = 0;
    for bits in 0..256usize {
        let mut odds = Odds::new([0.0; 4], 1.0);
        let mut encoded = bits;
        for depth in 0..2 {
            for rank in 0..2 {
                odds.set_took_for_test(depth, rank, (encoded % 4) as f64 / 4.0);
                encoded /= 4;
            }
        }
        for depth in 0..5 {
            for width in 0..9 {
                let old = plan_before::best_shape(odds, width, depth);
                let new = shape::best(&odds, width, depth);
                same_shape(&old, &new);
                checked += 1;
            }
        }
        for price in 0..3 {
            let mut table = Table::new();
            for i in 0..34usize {
                let value = match price {
                    0 => Some(4.0),
                    1 => Some(1.0 + i as f64),
                    _ => (i % 3 != 0).then_some(2.0),
                };
                if let Some(v) = value {
                    table.put(i as i64, v);
                }
            }
            let cost = Costs {
                window: &table,
                head_ms: 0.25,
                over_ms: 0.5,
                tree_over_ms: Some(1.0),
                measured: None,
            };
            for cap in 0..9u32 {
                for depth in 0..5usize {
                    for wider in [false, true] {
                        compare(odds, &cost, cap, depth, None, wider);
                        compare(
                            odds,
                            &cost,
                            cap,
                            depth,
                            Some(Grafts { rows: 3, hit: 0.75 }),
                            wider,
                        );
                        checked += 2;
                    }
                }
            }
        }
    }
    assert_eq!(checked, 149_760);
}

/// Upstream: `plan_equivalence_test.zig:74  test "planner equivalence: full
/// widths observations rates corrections and exceptional prices"`.
#[test]
fn full_widths_observations_rates_corrections_and_exceptional_prices() {
    let mut corrections = [Measured::default(); SIZES.len() + 1];
    for (i, m) in corrections.iter_mut().enumerate() {
        m.add(i as f64 / 8.0);
    }
    for prior in [
        [0.75, 0.08, 0.02, 0.01],
        [0.25, 0.25, 0.25, 0.25],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.1, 0.4, 0.3, 0.2],
        [1e-300, 0.0, 0.0, 0.0],
    ] {
        let mut odds = Odds::new(prior, 4.0);
        for i in 0..37usize {
            odds.observe(i % 16, i % 4, i % 3 == 0);
        }
        for price in 0..6 {
            let mut table = Table::new();
            for i in 0..34usize {
                let value = match price {
                    0 => 10.0,
                    1 => continue,
                    2 => 0.0,
                    3 => -(i as f64),
                    4 => f64::INFINITY,
                    _ => f64::NAN,
                };
                table.put(i as i64, value);
            }
            let cost = Costs {
                window: &table,
                head_ms: 0.5,
                over_ms: 1.0,
                tree_over_ms: None,
                measured: Some(&corrections),
            };
            for cap in [0u32, 1, 4, 8, 16, 24, 32, 64] {
                for depth in [0usize, 1, 4, 16, 17] {
                    compare(
                        odds,
                        &cost,
                        cap,
                        depth,
                        Some(Grafts {
                            rows: 20,
                            hit: 0.95,
                        }),
                        false,
                    );
                    compare(odds, &cost, cap, depth, None, true);
                }
            }
        }
    }
}

/// Upstream: `plan_equivalence_test.zig:127  test "planner equivalence: every
/// rank ordered tree through three nodes is covered"`.
#[test]
fn every_rank_ordered_tree_through_three_nodes_is_covered() {
    let trees = [
        [-1, -1, -1],
        [-1, -1, 0],
        [-1, -1, 1],
        [-1, 0, -1],
        [-1, 0, 0],
        [-1, 0, 1],
    ];
    let mut covered: u8 = 0;
    let mut table = Table::new();
    for i in 0..34usize {
        table.put(i as i64, 5.0);
    }
    let cost = Costs {
        window: &table,
        head_ms: 0.25,
        over_ms: 0.5,
        tree_over_ms: None,
        measured: None,
    };
    for encoded in 0..19_683usize {
        let mut bits = encoded;
        let mut odds = Odds::new([0.0; 4], 1.0);
        for depth in 0..3 {
            for rank in 0..3 {
                odds.set_took_for_test(depth, rank, (bits % 3) as f64 / 2.0);
                bits /= 3;
            }
        }
        let want = plan_before::best_shape(odds, 3, 3);
        let got = shape::best(&odds, 3, 3);
        same_shape(&want, &got);
        for (i, parents) in trees.iter().enumerate() {
            if got.parents == parents {
                let bit = 1u8 << i;
                if covered & bit == 0 {
                    for cap in 0..4u32 {
                        for depth in 0..4usize {
                            for wider in [false, true] {
                                compare(odds, &cost, cap, depth, None, wider);
                                compare(
                                    odds,
                                    &cost,
                                    cap,
                                    depth,
                                    Some(Grafts { rows: 2, hit: 0.5 }),
                                    wider,
                                );
                            }
                        }
                    }
                    covered |= bit;
                }
            }
        }
    }
    assert_eq!(covered, 63);
}
