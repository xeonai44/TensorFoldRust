//! Reference decisions replayed against `fixtures/golden.json`: depth,
//! joint, trees, calibration, rates, bit for bit.
//!
//! Port of the host tests in `zig/src/families/deepseek_v41/draft/golden_test.zig`
//! (133 lines). The first upstream test compares the table against
//! `lanes_test.servedCosts`; the same measurement is replayed here directly
//! from `costs.zig`'s `measured`.

#![cfg(test)]

use serde_json::Value;

use crate::draft_costs::{self, Costs, Point};
use crate::draft_depth::{Depth, Settings};
use crate::draft_joint::{self, Slot};
use crate::draft_tree::{self, Dup};

const GOLDEN: &str = include_str!("../fixtures/golden.json");

fn num(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

fn int(v: &Value) -> usize {
    v.as_u64().expect("integer") as usize
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().expect("array").iter().map(num).collect()
}

fn opt(v: &Value) -> Option<u32> {
    if v.is_null() {
        None
    } else {
        Some(v.as_u64().expect("integer") as u32)
    }
}

fn costs(root: &Value) -> Costs {
    let c = &root["costs"];
    Costs {
        verify: floats(&c["verify"]),
        draft: num(&c["draft"]),
        slot: num(&c["slot"]),
    }
}

/// Mirrors `golden_test.zig:41  test "the cost table equals calib.py's from the same timings"`.
#[test]
fn the_cost_table_equals_calib_pys_from_the_same_timings() {
    let parsed: Value = serde_json::from_str(GOLDEN).expect("golden");
    let rows = [
        21.954, 26.573, 31.977, 36.158, 40.852, 44.776, 47.237, 51.089, 57.951, 59.663,
        60.793, 62.458, 69.962, 70.85, 70.971, 72.362,
    ];
    let slot = 0.83f64;
    let wide = [
        Point {
            rows: 24,
            ms: 100.2 + slot,
        },
        Point {
            rows: 32,
            ms: 115.2 + slot,
        },
        Point {
            rows: 48,
            ms: 147.1 + 2.0 * slot,
        },
        Point {
            rows: 64,
            ms: 196.3 + 3.0 * slot,
        },
    ];
    let mine = draft_costs::measured(&rows, &wide, 3.61, slot);
    let want = costs(&parsed);
    assert_eq!(want.verify, mine.verify);
    assert_eq!(want.draft, mine.draft);
    assert_eq!(want.slot, mine.slot);
}

/// Mirrors `golden_test.zig:53  test "depth traces replay the Python decisions and state"`.
#[test]
fn depth_traces_replay_the_python_decisions_and_state() {
    let parsed: Value = serde_json::from_str(GOLDEN).expect("golden");
    let c = costs(&parsed);
    for trace in parsed["traces"].as_array().expect("traces") {
        let joint = trace["joint"].as_u64().expect("joint") as u8;
        let mut d = Depth::new(
            c.clone(),
            5,
            Settings {
                joint,
                ..Settings::default()
            },
        );
        for op in trace["ops"].as_array().expect("ops") {
            let kind = op["op"].as_str().expect("op");
            if kind == "joint" {
                let items = op["asks"].as_array().expect("asks");
                let confs: Vec<Vec<f64>> = items
                    .iter()
                    .map(|it| floats(&it["conf"]))
                    .collect();
                let asks: Vec<crate::draft_depth::Ask<'_>> = items
                    .iter()
                    .zip(&confs)
                    .map(|(it, conf)| crate::draft_depth::Ask {
                        slot: it["slot"].as_u64().expect("slot") as u32,
                        conf,
                        most: int(&it["most"]),
                        first: opt(&it["first"]),
                        position: u64::MAX,
                    })
                    .collect();
                let others: u64 = op["others"]
                    .as_array()
                    .expect("others")
                    .iter()
                    .map(|r| int(r) as u64)
                    .sum();
                let mut ks = vec![0usize; asks.len()];
                d.choose_joint(
                    &asks,
                    others,
                    op["others"].as_array().expect("others").len(),
                    None,
                    &mut ks,
                )
                .unwrap();
                for (w, &g) in op["ks"].as_array().expect("ks").iter().zip(&ks) {
                    assert_eq!(int(w), g);
                }
            } else if kind == "tree" {
                let sibs = floats(&op["sibs"]);
                let conf = floats(&op["conf"]);
                let got = d
                    .choose_tree(
                        op["slot"].as_u64().expect("slot") as u32,
                        &conf,
                        int(&op["most"]),
                        &sibs,
                        true,
                        opt(&op["first"]),
                        Dup {
                            ms: 0.4,
                            rows: true,
                        },
                        4,
                    )
                    .unwrap();
                assert_eq!(int(&op["k"]), got.k);
                for (w, &g) in op["lens"]
                    .as_array()
                    .expect("lens")
                    .iter()
                    .zip(got.lens.iter())
                {
                    assert_eq!(int(w), g);
                }
            } else if kind == "record" {
                let slot = op["slot"].as_u64().expect("slot") as u32;
                let tokens = if op["tokens"].is_null() {
                    None
                } else {
                    Some(int(&op["tokens"]))
                };
                d.record(slot, int(&op["rows"]), int(&op["keep"]), tokens)
                    .unwrap();
                d.bonus(slot, op["bonus"].as_u64().expect("bonus") as u32);
            } else if kind == "reset" {
                d.reset(op["slot"].as_u64().expect("slot") as u32);
            } else {
                let kept = floats(&op["kept"]);
                let prob = floats(&op["prob"]);
                assert_eq!(kept, d.cal.kept);
                assert_eq!(prob, d.cal.prob);
                for (s, w) in op["rates"]
                    .as_array()
                    .expect("rates")
                    .iter()
                    .enumerate()
                {
                    assert_eq!(num(w), d.rate(s as u32).unwrap());
                }
                for (i, w) in op["joint"].as_array().expect("joint").iter().enumerate() {
                    assert_eq!(num(w), d.joint_rate(i + 1));
                }
                assert_eq!(int(&op["zero"]) as u64, d.stats.zero);
                for ((r, k), j) in op["reached"]
                    .as_array()
                    .expect("reached")
                    .iter()
                    .zip(op["statkept"].as_array().expect("statkept"))
                    .zip(0..)
                {
                    assert_eq!(int(r) as u64, d.stats.reached[j]);
                    assert_eq!(int(k) as u64, d.stats.kept[j]);
                }
            }
        }
    }
}

/// Mirrors `golden_test.zig:106  test "tree plans, joint allocations and fairness weights equal Python's"`.
#[test]
fn tree_plans_joint_allocations_and_fairness_weights_equal_pythons() {
    let parsed: Value = serde_json::from_str(GOLDEN).expect("golden");
    let c = costs(&parsed);
    for p in parsed["plans"].as_array().expect("plans") {
        let qm = floats(&p["qm"]);
        let sibs = floats(&p["sibs"]);
        let cont = floats(&p["cont"]);
        let got = draft_tree::plan(
            &qm,
            &sibs,
            &cont,
            &c.verify,
            num(&p["rate"]),
            int(&p["least"]),
            Dup {
                ms: num(&p["dup"]),
                rows: true,
            },
            int(&p["rows"]),
            16,
        );
        assert_eq!(int(&p["k"]), got.k);
        for (w, &g) in p["lens"]
            .as_array()
            .expect("lens")
            .iter()
            .zip(got.lens.iter())
        {
            assert_eq!(int(w), g);
        }
        assert_eq!(num(&p["ms"]), got.ms);
        assert_eq!(num(&p["e"]), got.expected);
    }
    for p in parsed["allocs"].as_array().expect("allocs") {
        let qs_values = p["qs"].as_array().expect("qs");
        let qs: Vec<Vec<f64>> = qs_values.iter().map(floats).collect();
        let w = &p["w"];
        let slots: Vec<Slot<'_>> = qs
            .iter()
            .enumerate()
            .map(|(i, q)| Slot {
                qs: q,
                least: int(&p["lo"][i]),
                top: int(&p["top"][i]),
                weight: if w.is_null() { 1.0 } else { num(&w[i]) },
            })
            .collect();
        let mut ks = vec![0usize; qs.len()];
        let best = draft_joint::allocate(
            &slots,
            p["shared"].as_u64().expect("shared"),
            &c,
            num(&p["rate"]),
            p["max"].as_u64().expect("max"),
            &mut ks,
        );
        for (x, &k) in p["ks"].as_array().expect("ks").iter().zip(&ks) {
            assert_eq!(int(x), k);
        }
        assert_eq!(num(&p["best"]), best);
    }
    for p in parsed["weights"].as_array().expect("weights") {
        let items = p["tpr"].as_array().expect("tpr");
        let tpr: Vec<Option<f64>> = items
            .iter()
            .map(|x| if x.is_null() { None } else { Some(num(x)) })
            .collect();
        let mut out = vec![0.0f64; items.len()];
        draft_joint::weights(&tpr, num(&p["alpha"]), &mut out);
        let want = floats(&p["w"]);
        assert_eq!(want, out);
    }
}
