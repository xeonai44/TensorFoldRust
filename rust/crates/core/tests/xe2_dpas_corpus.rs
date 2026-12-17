//! The Xe2 DPAS model against the card's results on its corpus, and every
//! planted fault caught by those results.
//!
//! Port of `zig/src/core/contract/xe2_dpas_test.zig` (156 lines). The walks
//! that do not read the recorded corpus are mirrored inside `xe2_dpas.rs`.

use tensorfold_core::contract::xe2_dpas as dpas;
use tensorfold_core::contract::xe2_dpas::Kind;
use tensorfold_core::contract::xe2_dpas_cases as cases;
use tensorfold_core::contract::xe2_dpas_cases::Part;

const VECTORS: &str = include_str!("xe2_dpas_vectors.txt");

/// Every fault, in upstream's declaration order.
const FAULTS: [dpas::Fault; 18] = [
    dpas::Fault::Window26,
    dpas::Fault::Window28,
    dpas::Fault::GroupHalf,
    dpas::Fault::GroupDouble,
    dpas::Fault::Reverse,
    dpas::Fault::Truncate,
    dpas::Fault::AccFirst,
    dpas::Fault::NormaliseFlip,
    dpas::Fault::NoReset,
    dpas::Fault::Renormalise,
    dpas::Fault::TowardZero,
    dpas::Fault::TiesAway,
    dpas::Fault::Flush,
    dpas::Fault::IeeeZero,
    dpas::Fault::Tf32Nearest,
    dpas::Fault::NanPositive,
    dpas::Fault::Chain,
    dpas::Fault::Exact,
];

/// Every corpus part, in upstream's declaration order.
const PARTS: [Part; 4] = [Part::Handmade, Part::Special, Part::Sweep, Part::Random];

/// Every format, in upstream's declaration order.
const KINDS: [Kind; 3] = [Kind::Bf16, Kind::F16, Kind::Tf32];

fn bits(x: f32) -> u32 {
    x.to_bits()
}

fn words(text: &str, out: &mut [u32; 16]) -> usize {
    let mut n = 0;
    for w in text.split(',') {
        out[n] = u32::from_str_radix(w, 16).unwrap();
        n += 1;
    }
    n
}

struct Vector {
    part: Part,
    kind: Kind,
    a: [u32; 16],
    b: [u32; 16],
    acc: f32,
    out: u32,
}

fn part_of(name: &str) -> Option<Part> {
    PARTS
        .into_iter()
        .find(|p| format!("{p:?}").to_lowercase() == name)
}

fn kind_of(name: &str) -> Option<Kind> {
    KINDS
        .into_iter()
        .find(|k| format!("{k:?}").to_lowercase() == name)
}

fn parse(line: &str) -> Vector {
    let mut it = line.split(' ');
    let mut v = Vector {
        part: part_of(it.next().unwrap()).expect("part"),
        kind: kind_of(it.next().unwrap()).expect("kind"),
        a: [0; 16],
        b: [0; 16],
        acc: 0.0,
        out: 0,
    };
    assert_eq!(dpas::depth(v.kind), words(it.next().unwrap(), &mut v.a));
    assert_eq!(dpas::depth(v.kind), words(it.next().unwrap(), &mut v.b));
    v.acc = f32::from_bits(u32::from_str_radix(it.next().unwrap(), 16).unwrap());
    v.out = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
    v
}

/// The file's records after its comments and its `seed S tiles N` line.
fn records(lines: &mut std::str::Lines<'_>) -> (u64, usize) {
    for line in lines {
        if line.starts_with('#') {
            continue;
        }
        let mut it = line.split(' ');
        assert_eq!(it.next().unwrap(), "seed");
        let seed = u64::from_str_radix(it.next().unwrap(), 16).unwrap();
        assert_eq!(it.next().unwrap(), "tiles");
        let tiles = it.next().unwrap().parse().unwrap();
        return (seed, tiles);
    }
    panic!("NoHeader")
}

fn all() -> Vec<Vector> {
    let mut lines = VECTORS.lines();
    let _ = records(&mut lines);
    lines.map(parse).collect()
}

fn result(v: &Vector, model: &dpas::Model) -> u32 {
    let k = dpas::depth(v.kind);
    bits(dpas::mad_model(v.kind, model, &v.a[..k], &v.b[..k], v.acc).unwrap())
}

/// Upstream: `xe2_dpas_test.zig:60  test "xe2 dpas: the vectors are this
/// corpus's operands, in order, and the model gives the card's every result"`.
#[test]
fn the_vectors_are_this_corpuss_operands_in_order_and_the_model_gives_the_cards_every_result() {
    let mut lines = VECTORS.lines();
    let (seed, per_class) = records(&mut lines);
    let mut n = 0;
    for kind in KINDS {
        for part in PARTS {
            let list = cases::tiles(kind, part, seed, per_class);
            for (i, t) in list.iter().enumerate() {
                for mn in cases::recorded(part, i) {
                    let v = parse(lines.next().expect("VectorsEndEarly"));
                    let mut a = [0u32; 16];
                    let mut b = [0u32; 16];
                    cases::operands(kind, t, mn[0], mn[1], &mut a, &mut b);
                    let k = dpas::depth(kind);
                    assert_eq!(v.part, part);
                    assert_eq!(v.kind, kind);
                    assert_eq!(
                        &a[..k],
                        &v.a[..k],
                        "{kind:?} {part:?} tile {i} out {mn:?} a"
                    );
                    assert_eq!(
                        &b[..k],
                        &v.b[..k],
                        "{kind:?} {part:?} tile {i} out {mn:?} b"
                    );
                    assert_eq!(bits(t.c[mn[0]][mn[1]]), bits(v.acc));
                    assert_eq!(v.out, result(&v, &dpas::MEASURED));
                    n += 1;
                }
            }
        }
    }
    assert_eq!(lines.next(), None);
    assert!(n >= 500, "{n}");
}

fn index(part: Part) -> usize {
    PARTS.iter().position(|p| *p == part).unwrap()
}

/// Upstream: `xe2_dpas_test.zig:86  test "xe2 dpas: on the card's results
/// every planted fault is caught, each part its own, each hand-built case
/// one"`.
#[test]
fn on_the_cards_results_every_planted_fault_is_caught_each_part_its_own() {
    let list = all();
    for kind in KINDS {
        for fault in FAULTS {
            let Some(model) = dpas::faulty(kind, fault) else {
                continue;
            };
            let mut parts = [false; 4];
            for v in &list {
                if v.kind == kind && result(v, &model) != v.out {
                    parts[index(v.part)] = true;
                }
            }
            assert!(
                parts.iter().any(|p| *p),
                "{kind:?} {fault:?}: caught by {parts:?}"
            );
            for part in PARTS {
                for f in cases::required(part) {
                    if *f == fault {
                        assert!(parts[index(part)], "{kind:?} {fault:?} missed by {part:?}");
                    }
                }
            }
        }
    }
    for v in &list {
        if v.part == Part::Handmade {
            let mut caught = false;
            for fault in FAULTS {
                if let Some(model) = dpas::faulty(v.kind, fault) {
                    caught = caught || result(v, &model) != v.out;
                }
            }
            assert!(caught, "{:?} handmade: no fault caught", v.kind);
        }
    }
}
