//! Host tests from `zig/src/families/deepseek_v41/draft/cost_table_test.zig`
//! (292 lines): a table timed at the defaults' values, a launch step, a sparse
//! plan under a spent budget, repeated passes, stored tables by device and
//! weights, and a lone stream's choice under a measured table.
//!
//! The upstream test "the switch still forces plain at its threshold over a
//! table with a step" needs the Twin/Lanes runtime (`plain_streams_test.zig`)
//! and is skipped here; the knob itself is covered in `draft_calib_env.rs`.

#![cfg(test)]

use crate::draft_calib_env as calib_env;
use crate::draft_calib_measure as cm;
use crate::draft_costs::{self, Costs};
use crate::draft_depth::{Ask, Depth, Round, Settings};
use tensorfold_core::environment_read::ReadEnvironment;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

fn launch_table(base: f64, row: f64, step: f64) -> Costs {
    Costs {
        verify: (1..=32)
            .map(|r| base + row * (r - 1) as f64 + if r > 16 { step } else { 0.0 })
            .collect(),
        draft: 12.0,
        slot: 0.5,
    }
}

fn round_rows(c: Costs, set: Settings, n: usize, p: f64) -> usize {
    let mut d = Depth::new(c, 5, set);
    let conf = [p; 5];
    let asks: Vec<Ask<'_>> = (0..n)
        .map(|i| Ask {
            slot: i as u32,
            conf: &conf,
            most: 5,
            first: Some(7),
            position: 100,
        })
        .collect();
    let mut ks = vec![0usize; n];
    d.choose_joint(&asks, 0, 0, None, &mut ks).unwrap();
    ks.iter().map(|k| 1 + k).sum()
}

/// Mirrors `cost_table_test.zig:40  test "a table timed at the defaults' own values is the defaults' table, and the rule chooses as it did"`.
#[test]
fn a_table_timed_at_the_defaults_own_values_is_the_defaults_table() {
    let p = cm::Plan::init_wide(
        4,
        64,
        16,
        cm::LAUNCH_BOUND,
        true,
        &cm::LAUNCH_WIDE,
    )
    .expect("plan");
    assert_eq!(&cm::LAUNCH_WIDE[..], p.wide_buckets_of());
    let lin = draft_costs::defaults(64);
    let mut rank = [0.0f64; 1 + 16 + 1 + 2];
    rank[0] = lin.draft;
    for r in 1..=16u32 {
        rank[r as usize] = lin.window_ms(i64::from(r));
    }
    rank[17] = lin.window_ms(8);
    for (i, &b) in cm::LAUNCH_WIDE.iter().enumerate() {
        rank[18 + i] = lin.window_ms(i64::from(b));
    }
    assert_eq!(p.entries(), rank.len());
    let built = p.build(&[&rank]).expect("build");
    assert_eq!(32, built.verify.len());
    assert_eq!(lin.verify[..32], built.verify[..]);
    assert_eq!(lin.draft, built.draft);
    assert_eq!(0.0, built.slot);
    for joint in [0u8, 1, 2] {
        for conf in [0.95, 0.8, 0.6, 0.4] {
            for n in 1..5usize {
                let set = Settings {
                    joint,
                    ..Settings::default()
                };
                assert_eq!(
                    round_rows(lin.clone(), set, n, conf),
                    round_rows(built.clone(), set, n, conf)
                );
            }
        }
    }
}

/// Mirrors `cost_table_test.zig:59  test "a step at the second launch keeps a round at one launch when the rows do not pay for it"`.
#[test]
fn a_step_at_the_second_launch_keeps_a_round_at_one_launch() {
    let step = launch_table(28.0, 6.6, 28.0);
    let lin = draft_costs::defaults(64);
    for n in [3usize, 4] {
        assert!(round_rows(lin.clone(), Settings::default(), n, 0.95) > 16);
        assert!(round_rows(step.clone(), Settings::default(), n, 0.95) <= 16);
    }
    assert_eq!(
        round_rows(lin.clone(), Settings::default(), 1, 0.95),
        round_rows(step.clone(), Settings::default(), 1, 0.95)
    );
    let cheap = launch_table(28.0, 6.6, 2.0);
    assert!(round_rows(cheap, Settings::default(), 4, 0.95) > 16);
}

struct Env(HashMap<String, String>);

impl ReadEnvironment for Env {
    fn get(&self, name: &str) -> Option<String> {
        self.0.get(name).cloned()
    }
}

impl Env {
    fn new(pairs: &[(&str, &str)]) -> Env {
        Env(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
        )
    }
}

/// Mirrors `cost_table_test.zig:104  test "the launch-bound method is the backend's default and every knob still overrides it; the reference's is unchanged"`.
#[test]
fn the_launch_bound_method_is_the_backends_default_and_knobs_override_it() {
    assert_eq!(
        cm::LAUNCH_BOUND,
        cm::method_from(&Env::new(&[]), cm::LAUNCH_BOUND).unwrap()
    );
    assert_eq!(cm::Method::default(), cm::method(&Env::new(&[])).unwrap());
    assert_eq!(0, cm::method(&Env::new(&[])).unwrap().budget_ms);
    let m = cm::method_from(
        &Env::new(&[
            ("TF_DSV41_CALIB_BUDGET_MS", "0"),
            ("TF_DSV41_CALIB_REPS", "7"),
            ("TF_DSV41_CALIB_STAT", "median"),
        ]),
        cm::LAUNCH_BOUND,
    )
    .unwrap();
    assert_eq!(0, m.budget_ms);
    assert_eq!(7, m.reps);
    assert_eq!(cm::Stat::Median, m.stat);
    assert_eq!(1, m.warm);
    assert!(cm::method_from(
        &Env::new(&[("TF_DSV41_CALIB_BUDGET_MS", "x")]),
        cm::LAUNCH_BOUND
    )
    .is_err());
}

/// What a window of `rows` rows over `slots` slots costs on a launch-bound
/// model: two launches past 16 rows.
fn synthetic(rows: u32, slots: u32) -> f64 {
    let launches = f64::from(rows.div_ceil(16));
    28.0 * launches + 6.6 * f64::from(rows) + 7.0 * f64::from(slots - 1)
}

/// Mirrors `cost_table_test.zig:133  test "a sparse plan under a spent budget still gives a monotone 32-row table from a few timed windows"`.
#[test]
fn a_sparse_plan_under_a_spent_budget_still_gives_a_monotone_table() {
    let one = cm::Plan::init_wide(
        1,
        64,
        16,
        cm::LAUNCH_BOUND,
        true,
        &cm::LAUNCH_WIDE,
    )
    .expect("plan");
    assert_eq!(0, one.wide_buckets_of().len());
    let p = cm::Plan::init_wide(
        4,
        64,
        16,
        cm::LAUNCH_BOUND,
        true,
        &cm::LAUNCH_WIDE,
    )
    .expect("plan");
    assert_eq!(&cm::LAUNCH_WIDE[..], p.wide_buckets_of());
    let mut ms = vec![0.0f64; p.runs.len()];
    let mut timed = 0usize;
    let mut spent = 0.0f64;
    let mut pass_runs = 0usize;
    for (i, (r, y)) in p.runs.iter().zip(ms.iter_mut()).enumerate() {
        if i > 0 && !r.warm && !r.must && p.repeat(i) {
            *y = -1.0;
            continue;
        }
        let rows: u32 = r.segments().iter().map(|sg| sg.rows).sum();
        *y = if r.what == cm::What::Draft {
            12.0
        } else {
            synthetic(rows, u32::from(r.nsegs))
        };
        spent += *y;
        timed += 1;
        pass_runs += usize::from(!r.warm);
    }
    assert_eq!(2 + 9 + 1 + 2 + 1 + 4, timed);
    assert_eq!(13 + 4, pass_runs);
    let mut eights = 0usize;
    let mut pairs = 0usize;
    let mut passes = 0usize;
    for (r, &y) in p.runs.iter().zip(&ms) {
        if r.warm || y < 0.0 {
            continue;
        }
        eights += usize::from(r.what == cm::What::Sweep(8));
        pairs += usize::from(r.what == cm::What::Shared(0));
        passes += usize::from(r.what == cm::What::Draft);
    }
    assert_eq!(3, eights);
    assert_eq!(3, pairs);
    assert_eq!(1, passes);
    assert!(spent < 2000.0);
    let mut out = vec![0.0f64; p.entries()];
    p.values(&ms, &mut out).expect("values");
    let built = p.build(&[&out]).expect("build");
    assert_eq!(32, built.verify.len());
    for i in 1..built.verify.len() {
        assert!(built.verify[i] >= built.verify[i - 1]);
    }
    for r in [1u32, 2, 3, 4, 5, 6, 8, 12, 16] {
        assert!((synthetic(r, 1) - built.verify[r as usize - 1]).abs() <= 0.002);
    }
    assert!(
        ((synthetic(6, 1) + synthetic(8, 1)) / 2.0 - built.verify[6]).abs() <= 0.01
    );
    assert!(built.verify[16] - built.verify[15] > 20.0);
    assert_eq!(12.0, built.draft);
}

/// Mirrors `cost_table_test.zig:169  test "a plan with budget left repeats its passes, and a repeat never replaces an entry's first timed run"`.
#[test]
fn a_plan_with_budget_left_repeats_its_passes() {
    let p = cm::Plan::init_wide(
        2,
        64,
        16,
        cm::LAUNCH_BOUND,
        true,
        &cm::LAUNCH_WIDE,
    )
    .expect("plan");
    let mut first = 0usize;
    for (i, r) in p.runs.iter().enumerate() {
        let seen = p.runs[..i].iter().any(|o| !o.warm && o.what == r.what);
        assert_eq!(seen, p.repeat(i));
        first += usize::from(!r.warm && !seen);
    }
    assert_eq!(13, first);
}

struct TmpDir(std::path::PathBuf);

impl TmpDir {
    fn new() -> TmpDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "tf-dsv41-cost-table-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("tmp dir");
        TmpDir(p)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Mirrors `cost_table_test.zig:190  test "a stored table is read back only for the device and weights that stored it"`.
#[test]
fn a_stored_table_is_read_back_only_for_its_device_and_weights() {
    let tmp = TmpDir::new();
    let root = tmp.path().to_string_lossy().into_owned();
    let base = calib_env::Shape {
        slots: 4,
        world: 1,
        dspark: true,
        context: Some(1280),
        id: 0,
    };
    let mine = Costs {
        verify: vec![30.0, 40.0],
        draft: 10.0,
        slot: 1.0,
    };
    let theirs = Costs {
        verify: vec![50.0, 60.0],
        draft: 20.0,
        slot: 2.0,
    };
    let a = calib_env::Shape {
        id: 0xa1,
        ..base
    };
    let b = calib_env::Shape {
        id: 0xb2,
        ..base
    };
    let rec = calib_env::Record {
        method: cm::Method::default(),
        seconds: 1.0,
        ..calib_env::Record::default()
    };
    let pa = calib_env::store(&root, a, &mine, &rec, 1_791_504_000).unwrap();
    let p0 = calib_env::store(&root, base, &theirs, &rec, 1_791_504_001).unwrap();
    assert_ne!(
        std::path::Path::new(&pa).file_name(),
        std::path::Path::new(&p0).file_name()
    );
    let got = calib_env::load(
        &calib_env::Knobs {
            mode: Some("zig".to_owned()),
            dir: Some(root.clone()),
            ..calib_env::Knobs::default()
        },
        a,
        64,
    )
    .unwrap();
    assert_eq!(calib_env::Source::Cached, got.source);
    assert_eq!(10.0, got.costs.draft);
    let none = calib_env::load(
        &calib_env::Knobs {
            mode: Some("zig".to_owned()),
            dir: Some(root.clone()),
            ..calib_env::Knobs::default()
        },
        b,
        64,
    )
    .unwrap();
    assert_eq!(calib_env::Source::Measure, none.source);
    let unnamed = calib_env::load(
        &calib_env::Knobs {
            mode: Some("zig".to_owned()),
            dir: Some(root.clone()),
            ..calib_env::Knobs::default()
        },
        base,
        64,
    )
    .unwrap();
    assert_eq!(calib_env::Source::Cached, unnamed.source);
    assert_eq!(20.0, unnamed.costs.draft);
}

/// Tokens a lone stream drafting `k` of chain chance `p` commits a round, on
/// average.
fn committed(p: f64, k: usize) -> f64 {
    let mut run = 1.0f64;
    let mut e = 1.0f64;
    for _ in 0..k {
        run *= p;
        e += run;
    }
    e
}

/// The drafts the rule gives a lone stream at chain chance `p`, once its rate
/// has settled on its own rounds.
fn lone_drafts(c: Costs, p: f64) -> usize {
    let mut d = Depth::new(c, 5, Settings::default());
    let conf = [p; 5];
    let mut k = 0usize;
    for _ in 0..40 {
        let ask = [Ask {
            slot: 0,
            conf: &conf,
            most: 5,
            first: Some(7),
            position: 100,
        }];
        let mut ks = [0usize; 1];
        d.choose_joint(&ask, 0, 0, Some(true), &mut ks).unwrap();
        k = ks[0];
        let round = Round {
            tokens: committed(p, k),
            ms: d.round_ms(k as u64 + 1, 1, true),
        };
        d.state(0).unwrap().rounds.push(round);
    }
    k
}

/// Mirrors `cost_table_test.zig:233  test "a lone stream's choice under the measured table is never worse, under the measured costs, than the default table's"`.
#[test]
fn a_lone_streams_choice_under_the_measured_table_is_never_worse() {
    let xs = [1u32, 2, 3, 4, 5, 6, 8, 16];
    let ys = [28.4, 37.5, 44.2, 50.9, 58.75, 66.6, 82.3, 152.0];
    let mut buf = [0.0f64; 32];
    for (i, v) in buf.iter_mut().enumerate() {
        let r = i as u32 + 1;
        let mut k = 0usize;
        while k + 2 < xs.len() && xs[k + 1] < r {
            k += 1;
        }
        let f = f64::from(r - xs[k]) / f64::from(xs[k + 1] - xs[k]);
        *v = ys[k] + (ys[k + 1] - ys[k]) * f + if r > 16 { 19.5 } else { 0.0 };
    }
    let measured = Costs {
        verify: buf.to_vec(),
        draft: 6.42,
        slot: 7.96,
    };
    let lin = draft_costs::defaults(64);
    for p in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9] {
        let km = lone_drafts(measured.clone(), p);
        let kd = lone_drafts(lin.clone(), p);
        let got = committed(p, km)
            / (measured.window_ms(km as i64 + 1) + measured.draft);
        let base = committed(p, kd)
            / (measured.window_ms(kd as i64 + 1) + measured.draft);
        assert!(got >= base - 1e-9);
        assert!(km <= kd);
    }
}

/// Mirrors `cost_table_test.zig:265  test "a stored table whose pass is implausible against its rows is never read back"`.
#[test]
fn a_stored_table_whose_pass_is_implausible_is_never_read_back() {
    let tmp = TmpDir::new();
    let root = tmp.path().to_string_lossy().into_owned();
    let want = calib_env::Shape {
        slots: 4,
        world: 1,
        dspark: true,
        context: Some(1280),
        id: 0xa1,
    };
    let bad = Costs {
        verify: vec![28.4, 37.5],
        draft: 105.0,
        slot: 8.0,
    };
    let rec = calib_env::Record {
        method: cm::Method::default(),
        seconds: 1.0,
        ..calib_env::Record::default()
    };
    let path = calib_env::store(&root, want, &bad, &rec, 1_791_504_000).unwrap();
    let got = calib_env::load(
        &calib_env::Knobs {
            mode: Some("zig".to_owned()),
            dir: Some(root.clone()),
            ..calib_env::Knobs::default()
        },
        want,
        64,
    )
    .unwrap();
    assert_eq!(calib_env::Source::Measure, got.source);
    let explicit = calib_env::load(
        &calib_env::Knobs {
            mode: Some("cached".to_owned()),
            file: Some(path),
            ..calib_env::Knobs::default()
        },
        want,
        64,
    );
    assert!(matches!(
        explicit,
        Err(calib_env::Error::Costs(draft_costs::Error::ImplausibleCosts))
    ));
}
