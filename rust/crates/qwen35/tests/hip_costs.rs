//! The cost table HIP hands the lane core, built through `hip_costs.forwards`
//! on a rig that records instead of timing.
//! Mirrors `zig/src/families/qwen3_5/backend/hip/engine/hip_costs_test.zig`
//! (8 tests) and the shared-costs walks in `zig/src/hip_serve/costs.zig`.

use std::collections::HashSet;
use tensorfold_lanes::{Config, Model};
use tensorfold_qwen35::hip_costs::{self as costs, Costs, Request, Timed, runs};
use tensorfold_qwen35::round_shape::bucket_of;

/// Records each forward's windows; a forward's ms is its call number, so a
/// price names the forward it came from.
struct Rig {
    calls: Vec<Vec<usize>>,
}

impl Timed for Rig {
    type Error = ();

    fn time(&mut self, widths: &[usize]) -> Result<f64, ()> {
        self.calls.push(widths.to_vec());
        Ok(self.calls.len() as f64)
    }
}

impl Rig {
    fn new() -> Rig {
        Rig { calls: Vec::new() }
    }

    /// The windows of the forward that `ms` came from (none: a price no
    /// single forward gave).
    fn of(&self, ms: f64) -> Result<&[usize], ()> {
        if ms != ms.round() || ms < 1.0 || ms > self.calls.len() as f64 {
            return Err(());
        }
        Ok(&self.calls[ms as usize - 1])
    }
}

fn rows_of(widths: &[usize]) -> usize {
    widths.iter().sum()
}

/// The shared table the lane core builds from the timed costs, as its rounds
/// read it.
fn core_table(c: &Costs, batch_rows: u32) -> Config {
    Config::new(
        &Model {
            exact_width: 16,
            hidden_rows: true,
            batch_rows,
            window_costs: &c.window[..c.windows],
            shared_costs: &c.shared[..c.shareds],
            ..Model::default()
        },
        batch_rows,
        3,
    )
    .expect("lane config")
}

/// Upstream: `hip_costs_test.zig:45`.
#[test]
fn every_total_row_count_prices_at_one_forward_of_the_row_bucket_it_pads_to_over_the_served_streams() {
    let mut r = Rig::new();
    let mut c = Costs::default();
    costs::forwards(&mut r, 4, 64, &mut c).unwrap();
    let cfg = core_table(&c, 64);
    for total in 1..65usize {
        let ms = cfg.shared_costs.get(total as i64).unwrap();
        let timed = r.of(ms).unwrap();
        assert_eq!(bucket_of(total, 64), rows_of(timed));
        assert_eq!(4.min(rows_of(timed)), timed.len());
        assert_eq!(
            ms,
            cfg.shared_costs
                .get(bucket_of(total, 64) as i64)
                .unwrap()
        );
    }
}

/// Upstream: `hip_costs_test.zig:65`.
#[test]
fn a_total_past_the_rows_the_served_windows_hold_prices_at_the_forward_of_the_bucket_it_pads_to() {
    let mut r = Rig::new();
    let mut c = Costs::default();
    // four streams of 16-row windows hold 64 rows: a 65-row total pads to the
    // 128-row bucket
    costs::forwards(&mut r, 4, 128, &mut c).unwrap();
    let cfg = core_table(&c, 128);
    assert_eq!(&[32, 32, 32, 32], r.of(cfg.shared_costs.get(65).unwrap()).unwrap());
    for total in 1..129usize {
        let timed = r.of(cfg.shared_costs.get(total as i64).unwrap()).unwrap();
        assert_eq!(bucket_of(total, 128), rows_of(timed));
        assert_eq!(4.min(rows_of(timed)), timed.len());
    }
}

/// Upstream: `hip_costs_test.zig:81`.
#[test]
fn shared_timings_split_a_buckets_rows_evenly_over_the_served_streams_past_eight_of_them() {
    let mut r = Rig::new();
    let mut c = Costs::default();
    costs::forwards(&mut r, 3, 48, &mut c).unwrap();
    let three: [&[usize]; 7] = [
        &[1],
        &[1, 1],
        &[2, 1, 1],
        &[3, 3, 2],
        &[6, 5, 5],
        &[11, 11, 10],
        &[16, 16, 16],
    ];
    assert_eq!(16 + three.len(), r.calls.len());
    for (want, got) in three.iter().zip(r.calls[16..].iter()) {
        assert_eq!(*want, got.as_slice());
    }
    // past the 32-row bucket a round pads to the limit: 48 rows
    for total in 33..49usize {
        assert_eq!(
            &[16, 16, 16],
            r.of(c.shared[total - 1].ms).unwrap()
        );
    }
    assert_eq!(48, c.shareds);

    let mut wide = Rig::new();
    costs::forwards(&mut wide, 12, 192, &mut c).unwrap();
    let twelve = [16usize; 12];
    assert_eq!(
        twelve.as_slice(),
        wide.calls.last().unwrap().as_slice()
    );
    assert_eq!(192, c.shareds);
}

/// Upstream: `hip_costs_test.zig:107`.
#[test]
fn a_table_past_its_entries_still_prices_every_total_of_the_last_bucket_at_that_buckets_forward() {
    let mut r = Rig::new();
    let mut c = Costs::default();
    costs::forwards(&mut r, 20, 320, &mut c).unwrap();
    assert_eq!(c.shared.len(), c.shareds);
    let cfg = core_table(&c, 320);
    let twenty = [16usize; 20];
    for total in 65..321usize {
        assert_eq!(
            twenty.as_slice(),
            r.of(cfg.shared_costs.get(total as i64).unwrap()).unwrap()
        );
    }
}

/// Upstream: `hip_costs_test.zig:119`.
#[test]
fn the_lone_window_table_stays_one_window_of_each_width_to_the_widest() {
    for streams in [1usize, 4] {
        let mut r = Rig::new();
        let mut c = Costs::default();
        costs::forwards(&mut r, streams, 16 * streams, &mut c).unwrap();
        assert_eq!(16, c.windows);
        for (idx, w) in c.window[..c.windows].iter().enumerate() {
            let width = idx + 1;
            assert_eq!(width as u32, w.width);
            assert_eq!(&[width], r.of(w.ms).unwrap());
        }
    }
}

/// Upstream: `hip_costs_test.zig:132`.
#[test]
fn a_lone_window_times_one_repeated_token_shared_rows_carry_a_token_a_row_inside_the_vocabulary() {
    let mut tokens = [0u32; 256];
    costs::fill_tokens(&mut tokens, 1, 248320);
    for &t in &tokens {
        assert_eq!(1, t);
    }

    costs::fill_tokens(&mut tokens, 4, 248320);
    let mut seen = HashSet::new();
    for &t in &tokens {
        assert!(t > 0 && t < 248320);
        assert!(seen.insert(t));
    }

    costs::fill_tokens(&mut tokens[..16], 2, 1000);
    for &t in &tokens[..16] {
        assert!(t > 0 && t < 1000);
    }
}

/// Upstream: `hip_costs_test.zig:152`.
#[test]
fn shared_rows_stay_distinct_over_any_vocabulary_spans_7919_or_7927_divide_included() {
    // 15839 and 15855 ids: spans of twice 7919 and twice 7927
    for vocab in [15839usize, 15855, 65537, 151936, 248320] {
        let mut tokens = [0u32; 256];
        costs::fill_tokens(&mut tokens, 2, vocab);
        let mut seen = HashSet::new();
        for &t in &tokens {
            assert!(seen.insert(t));
        }
    }
}

/// Upstream: `hip_costs_test.zig:168`.
#[test]
fn a_timed_rounds_tokens_and_greedy_draws_follow_its_windows_one_repeated_token_alone_a_token_a_row_shared() {
    let mut tokens = [0u32; 8];
    let mut reqs = [Request {
        sampling: None,
        position: 0,
    }; 8];

    assert_eq!(5, costs::fill_round(&mut tokens, &mut reqs, &[5], 248320));
    for &t in &tokens[..5] {
        assert_eq!(1, t);
    }
    for (j, q) in reqs[..5].iter().enumerate() {
        assert!(q.sampling.is_none());
        assert_eq!(reqs[0].position + j as u64, q.position);
    }

    assert_eq!(
        5,
        costs::fill_round(&mut tokens, &mut reqs, &[2, 3], 248320)
    );
    let mut seen = HashSet::new();
    for &t in &tokens[..5] {
        assert!(seen.insert(t));
    }
    // each window's draws start at the same position
    for pair in [[0usize, 2], [1, 3]] {
        assert_eq!(reqs[pair[0]].position, reqs[pair[1]].position);
    }
    assert_eq!(reqs[2].position + 2, reqs[4].position);
    for q in &reqs[..5] {
        assert!(q.sampling.is_none());
    }
}

/// Port-added: mirrors `zig/src/hip_serve/costs.zig:29`'s long-row run rule.
#[test]
fn a_forward_of_long_rows_runs_once_warm_and_once_timed_a_shorter_one_keeps_the_default_runs() {
    assert_eq!(costs::WARM, runs(7).warm);
    assert_eq!(costs::REPS, runs(7).reps);
    assert_eq!(1, runs(8).warm);
    assert_eq!(1, runs(8).reps);
    assert_eq!(1, runs(256).reps);
}

/// Port-added: mirrors `zig/src/hip_serve/costs.zig:112`'s pooling walk.
#[test]
fn windows_pools_a_rising_added_row_step_across_tile_boundaries_while_leaving_concave_rows_alone() {
    struct Script(Vec<f64>);
    impl Timed for Script {
        type Error = ();
        fn time(&mut self, widths: &[usize]) -> Result<f64, ()> {
            Ok(self.0[widths[0] - 1])
        }
    }
    let mut c = Costs::default();
    costs::windows(&mut Script(vec![10.0, 13.0, 15.0, 16.0]), 4, &mut c).unwrap();
    assert_eq!(4, c.windows);
    for (i, want) in [10.0f64, 13.0, 15.0, 16.0].iter().enumerate() {
        assert!((want - c.window[i].ms).abs() < 1e-12);
    }
    costs::windows(&mut Script(vec![10.0, 11.0, 14.0, 15.0]), 4, &mut c).unwrap();
    for (i, want) in [10.0f64, 12.0, 14.0, 15.0].iter().enumerate() {
        assert!((want - c.window[i].ms).abs() < 1e-12);
    }
    costs::windows(
        &mut Script(vec![10.0, 11.0, 14.0, 15.0, 21.0, 22.0, 25.0, 26.0]),
        8,
        &mut c,
    )
    .unwrap();
    assert_eq!(8, c.windows);
    for (i, want) in [10.0f64, 12.0, 14.0, 15.0, 21.0, 23.0, 25.0, 26.0]
        .iter()
        .enumerate()
    {
        assert!((want - c.window[i].ms).abs() < 1e-12);
    }
}
