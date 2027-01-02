//! Host walks over the prefill and DSpark emitters: mirrors the prompt half
//! of `block_test.zig:149`, `emit_pins_test.zig:41`, and the DSpark walks of
//! `mhc_pfdec_test.zig:315`/`:414`, plus labelled port-added walks.

use std::collections::{HashMap, HashSet};

use sha2::{Digest, Sha256};

use crate::block::{Options, Pool, Widths};
use crate::block_calls::{Begin, Dt};
use crate::block_prefill::{Part, Span};
use crate::block_prefill_window::{
    emit_multi, emit_prefill, emit_replay, emit_tbo, own_calls_owned,
};
use crate::block_window::{OArg, OCall, ORole};
use crate::config::Config;
use crate::dspark_emit_window::{emit_ingest, emit_pass, emit_pass_slots};
use crate::widths_listing::{parse_dense, parse_experts};

fn widths() -> Widths {
    let mut w = Widths::default();
    parse_dense(&mut w, include_str!("../fixtures/dense-k2.txt")).unwrap();
    parse_experts(&mut w, include_str!("../fixtures/expert-k2.txt")).unwrap();
    w
}

/// `prefill_heads_test.zig:11  widths`: the fixtures plus x3gm widths for
/// every layer and the wo_a group aliases.
fn widths_pins() -> Widths {
    let mut w = widths();
    for layer in 0..43u32 {
        w.gm.insert(
            layer,
            [(1 << 4) | (1 << 6) | (1 << 8), (1 << 4) | (1 << 10)],
        );
    }
    for layer in 0..43u32 {
        for g in 4..8u32 {
            let first = format!("L{layer}.attn.wo_a.0");
            let k2 = w.k2(&first).unwrap();
            w.dense.insert(format!("L{layer}.attn.wo_a.{g}"), k2);
        }
    }
    w
}

fn float_widths() -> Widths {
    let mut w = widths_pins();
    for proj in crate::float_linear::PROJECTIONS {
        w.dense.insert(format!("L2.attn.{proj}"), 0);
    }
    w
}

fn plain_launches(cs: &[OCall]) -> HashMap<String, OCall> {
    let mut out = HashMap::new();
    for call in cs {
        if call.name != "_plain" {
            continue;
        }
        let name = match &call.args[2].arg.tensor().unwrap().role {
            ORole::Weight(w) => w.clone(),
            _ => continue,
        };
        if !name.ends_with(".plain") {
            continue;
        }
        let y = call.args[4].arg.tensor().unwrap();
        assert_eq!(y.stride[0], call.args[6].arg.as_i().unwrap());
        assert_eq!(call.args[7].arg.as_i().unwrap(), 256);
        assert!(
            !matches!(call.args[8].arg, OArg::B(true)) && matches!(call.args[9].arg, OArg::B(true))
        );
        assert_eq!(y.shape[1], call.grid[1]);
        out.insert(name, call.clone());
    }
    out
}

fn expect_no_exl3(arg: &OArg) {
    match arg {
        OArg::List(items) => {
            for item in items {
                expect_no_exl3(item);
            }
        }
        OArg::T(t) | OArg::OpaqueTable(t) => {
            let name = match &t.role {
                ORole::Weight(n) => n.as_str(),
                ORole::Buf(n) => n.strip_prefix("s.").unwrap_or(n),
                ORole::Empty => return,
            };
            for proj in crate::float_linear::PROJECTIONS {
                let prefix = format!("L2.attn.{proj}.");
                if name.starts_with(&prefix) {
                    assert!(name.ends_with(".plain"), "EXL3 part {name}");
                }
            }
        }
        _ => {}
    }
}

/// Mirrors `block_test.zig:149` prompt-segment half: a float projection runs
/// on `_plain` into its own columns in a prompt segment too.
#[test]
fn a_float_projection_runs_on_plain_into_its_own_columns_in_a_prompt_segment() {
    let mut w = float_widths();
    let c = Config::default();
    w.gm.insert(2, [(1 << 4) | (1 << 6) | (1 << 8), (1 << 4) | (1 << 10)]);
    let segment_calls = emit_prefill(&c, &w, Options::default(), &[2], 64, 0, false).unwrap();
    let segment = plain_launches(&segment_calls);
    for name in [
        "L2.attn.wq_a.plain",
        "L2.attn.comp_wkv.plain",
        "L2.attn.comp_wgate.plain",
        "L2.attn.ix_wq_b.plain",
    ] {
        assert!(segment.contains_key(name), "missing {name}");
    }
    for call in &segment_calls {
        for named in &call.args {
            expect_no_exl3(&named.arg);
        }
    }
    let kept = plain_launches(
        &emit_prefill(&c, &widths_pins(), Options::default(), &[2], 64, 0, false).unwrap(),
    );
    assert!(kept.is_empty());
}

// -- DSpark PFDEC / defer walks (mhc_pfdec_test.zig:315, :414) ------------------

fn served_options(limit: i64, pf: i64, deferred: bool) -> Options {
    let pages = limit / Pool::PAGE;
    Options {
        limit,
        r1: true,
        mhc_defer: deferred,
        expert_topp: Some(0.85),
        index_budget: 64 << 20,
        rows: true,
        rope_rows: limit + 2048,
        taps: true,
        mhc_pf_rows: pf,
        pool: Some(Pool {
            comp_pages: pages + 1,
            ik_pages: pages + 1,
            pts: pages,
            split: false,
            early: false,
            union_cap: 128 << 20,
        }),
        ..Options::default()
    }
}

fn same_box(x: &OArg, y: &OArg) -> bool {
    match (x, y) {
        (OArg::T(a), OArg::T(b)) | (OArg::OpaqueTable(a), OArg::OpaqueTable(b)) => {
            let role_ok = match (&a.role, &b.role) {
                (ORole::Weight(p), ORole::Weight(q)) => p == q,
                (ORole::Buf(p), ORole::Buf(q)) => p == q,
                (ORole::Empty, ORole::Empty) => true,
                _ => false,
            };
            role_ok
                && a.dt == b.dt
                && a.shape == b.shape
                && a.stride == b.stride
                && a.offset == b.offset
        }
        (OArg::I(a), OArg::I(b)) => a == b,
        (OArg::F(a), OArg::F(b)) => a == b,
        (OArg::B(a), OArg::B(b)) => a == b,
        (OArg::None, OArg::None) => true,
        (OArg::List(a), OArg::List(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(p, q)| same_box(p, q))
        }
        _ => false,
    }
}

fn same_call(x: &OCall, y: &OCall) -> bool {
    x.name == y.name
        && x.triton == y.triton
        && x.glue == y.glue
        && x.begin == y.begin
        && x.grid == y.grid
        && x.side == y.side
        && x.fork == y.fork
        && x.join == y.join
        && x.args.len() == y.args.len()
        && x.args
            .iter()
            .zip(&y.args)
            .all(|(p, q)| p.name == q.name && same_box(&p.arg, &q.arg))
}

fn named<'a>(c: &'a OCall, name: &str) -> &'a OArg {
    c.args
        .iter()
        .find(|x| x.name == name)
        .map(|x| &x.arg)
        .unwrap_or_else(|| panic!("{}: no argument {name}", c.name))
}

fn is_empty_arg(x: &OArg) -> bool {
    matches!(x, OArg::T(t) if t.role == ORole::Empty)
}

struct Site<'a> {
    mode: i64,
    n: i64,
    x: &'a OArg,
    xout: Option<&'a OArg>,
    g: Option<&'a OArg>,
    post: Option<&'a OArg>,
    comb: Option<&'a OArg>,
    pre: Option<&'a OArg>,
    fnw: &'a OArg,
    part: &'a OArg,
    c: &'a OArg,
    tap: Option<&'a OArg>,
    nw: &'a OArg,
    out: &'a OArg,
    base: &'a OArg,
    scale: &'a OArg,
    next: [&'a OArg; 3],
    consts: [&'a OArg; 4],
    begin: Begin,
    calls: usize,
}

fn off_site(cs: &[OCall], i: usize) -> Option<Site<'_>> {
    let c = &cs[i];
    if c.name == "tf_dsv41_mhc_cuda_v1.run" {
        let a = &c.args;
        let mode = a[19].arg.as_i().unwrap();
        if mode == 3 {
            return None;
        }
        let has_coef = i + 1 < cs.len() && cs[i + 1].name == "tf_dsv41_mhc_cuda_v1.coef";
        return Some(Site {
            mode,
            n: a[18].arg.as_i().unwrap(),
            x: &a[0].arg,
            xout: if mode == 0 { Some(&a[1].arg) } else { None },
            g: if mode == 0 { Some(&a[2].arg) } else { None },
            post: if mode == 0 { Some(&a[3].arg) } else { None },
            comb: if mode == 0 { Some(&a[4].arg) } else { None },
            pre: if mode != 1 { Some(&a[5].arg) } else { None },
            fnw: &a[6].arg,
            part: &a[9].arg,
            c: &a[10].arg,
            tap: if is_empty_arg(&a[11].arg) {
                None
            } else {
                Some(&a[11].arg)
            },
            nw: &a[12].arg,
            out: &a[13].arg,
            base: &a[7].arg,
            scale: &a[8].arg,
            next: [&a[14].arg, &a[15].arg, &a[16].arg],
            consts: [&a[20].arg, &a[21].arg, &a[22].arg, &a[23].arg],
            begin: c.begin,
            calls: if has_coef { 2 } else { 1 },
        });
    }
    if c.name == "_site" && matches!(named(c, "MIX"), OArg::B(true)) {
        let f = &cs[i + 1];
        assert_eq!(f.name, "_finish_k");
        assert!(matches!(named(f, "COEF"), OArg::B(true)));
        let post = matches!(named(c, "POST_ON"), OArg::B(true));
        let coll = named(c, "COLLAPSE").as_i().unwrap();
        return Some(Site {
            mode: if post {
                0
            } else if coll == 1 {
                1
            } else {
                2
            },
            n: named(c, "R").as_i().unwrap(),
            x: named(c, "X"),
            xout: if post { Some(named(c, "XOUT")) } else { None },
            g: if post { Some(named(c, "G")) } else { None },
            post: if post { Some(named(c, "POST")) } else { None },
            comb: if post { Some(named(c, "COMB")) } else { None },
            pre: if coll == 2 {
                Some(named(c, "PRE"))
            } else {
                None
            },
            fnw: named(c, "FN"),
            part: named(c, "PART"),
            c: named(c, "C"),
            tap: if matches!(named(c, "TAP_ON"), OArg::B(true)) {
                Some(named(c, "TAP"))
            } else {
                None
            },
            nw: named(f, "NW"),
            out: named(f, "OUT"),
            base: named(f, "BASE"),
            scale: named(f, "SCALE"),
            next: [named(f, "PRE"), named(f, "POST"), named(f, "COMB")],
            consts: [
                named(f, "eps"),
                named(f, "hc_eps"),
                named(f, "post_alpha"),
                named(f, "ITERS"),
            ],
            begin: c.begin,
            calls: 2,
        });
    }
    None
}

fn expect_pf(cs: &[OCall], j: usize, s: &Site<'_>, deferred: bool) {
    let p = &cs[j];
    let f = &cs[j + 1];
    let k = &cs[j + 2];
    assert_eq!(p.name, "tf_dsv41_mhc_pf_v1.run");
    assert_eq!(f.name, "_finish_k");
    assert_eq!(k.name, "tf_dsv41_mhc_cuda_v1.coef");
    let a = &p.args;
    assert!(s.begin == p.begin && f.begin == Begin::None && k.begin == Begin::None);
    assert_eq!(s.mode, a[11].arg.as_i().unwrap());
    assert_eq!(s.n, a[10].arg.as_i().unwrap());
    assert!(same_box(s.x, &a[0].arg));
    let slots: [(&Option<&OArg>, usize); 6] = [
        (&s.xout, 1),
        (&s.g, 2),
        (&s.post, 3),
        (&s.comb, 4),
        (&s.pre, 5),
        (&s.tap, 9),
    ];
    for (v, idx) in slots {
        match v {
            Some(x) => assert!(same_box(x, &a[idx].arg)),
            None => assert!(is_empty_arg(&a[idx].arg)),
        }
    }
    assert!(same_box(s.fnw, &a[6].arg));
    assert!(same_box(s.part, &a[7].arg));
    assert!(same_box(s.c, &a[8].arg));
    assert!(!matches!(named(f, "COEF"), OArg::B(true)));
    assert!(matches!(named(f, "NORM_FIRST"), OArg::B(true)));
    assert!(matches!(named(f, "UNROLL"), OArg::B(true)));
    assert_eq!(named(f, "BLOCK").as_i().unwrap(), 1024);
    assert_eq!(f.grid, [s.n, 1, 1]);
    assert!(same_box(s.part, named(f, "PART")));
    assert!(same_box(s.c, named(f, "C")));
    assert!(same_box(s.nw, named(f, "NW")));
    assert!(same_box(s.out, named(f, "OUT")));
    assert!(same_box(s.consts[0], named(f, "eps")));
    let b = &k.args;
    assert!(same_box(s.part, &b[0].arg));
    assert!(same_box(s.base, &b[1].arg));
    assert!(same_box(s.scale, &b[2].arg));
    for q in 0..3 {
        assert!(same_box(s.next[q], &b[3 + q].arg));
    }
    assert_eq!(s.n, b[6].arg.as_i().unwrap());
    for q in 0..4 {
        assert!(same_box(s.consts[q], &b[7 + q].arg));
    }
    assert_eq!(deferred, k.defer_side);
    assert!(!p.defer_side && !f.defer_side && !f.defer_join && !k.defer_join);
}

fn expect_swap(off: &[OCall], on: &[OCall], pf: bool, deferred: bool) -> usize {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut sites = 0usize;
    while i < off.len() {
        if pf {
            if let Some(s) = off_site(off, i) {
                expect_pf(on, j, &s, deferred);
                i += s.calls;
                j += 3;
                sites += 1;
                continue;
            }
        }
        assert!(j < on.len());
        assert!(
            same_call(&off[i], &on[j]),
            "off call {i} ({}) / on call {j} ({})",
            off[i].name,
            on[j].name
        );
        assert_eq!(off[i].defer_side, on[j].defer_side);
        i += 1;
        j += 1;
    }
    assert_eq!(on.len(), j);
    sites
}

fn mixing_sites(cs: &[OCall]) -> usize {
    (0..cs.len()).filter(|&i| off_site(cs, i).is_some()).count()
}

fn roles_deferred_owned(
    arg: &OArg,
    mine: &mut HashSet<String>,
    other: &HashSet<String>,
    out: &mut Vec<String>,
) {
    match arg {
        OArg::T(t) | OArg::OpaqueTable(t) => {
            if let ORole::Buf(b) = &t.role {
                mine.insert(b.clone());
                if other.contains(b) && !out.contains(b) {
                    out.push(b.clone());
                }
            }
        }
        OArg::List(items) => {
            for y in items {
                roles_deferred_owned(y, mine, other, out);
            }
        }
        _ => {}
    }
}

fn shared_deferred_owned(cs: &[OCall]) -> Vec<String> {
    let mut main_t = HashSet::new();
    let mut side_t = HashSet::new();
    let mut out = Vec::new();
    let mut open = false;
    for c in cs {
        if c.defer_join {
            assert!(open);
            open = false;
            side_t.clear();
        }
        if c.defer_side {
            assert!(!open, "deferred twice");
            open = true;
            main_t.clear();
        }
        if c.defer_side {
            for x in &c.args {
                roles_deferred_owned(&x.arg, &mut side_t, &main_t, &mut out);
            }
        } else {
            for x in &c.args {
                roles_deferred_owned(&x.arg, &mut main_t, &side_t, &mut out);
            }
        }
    }
    assert!(!open);
    out
}

fn expect_joined(cs: &[OCall]) -> Vec<String> {
    let mut pending = false;
    for c in cs {
        if c.defer_join {
            assert!(pending, "unexpected join at {}", c.name);
            pending = false;
        }
        let reads = c.name == "tf_dsv41_mhc_pf_v1.run"
            || c.name == "tf_dsv41_mhc_cuda_v1.run"
            || c.name == "_site";
        if reads {
            assert!(!pending, "{} reads deferred coefficients", c.name);
        }
        if c.defer_side {
            pending = true;
        }
    }
    assert!(!pending);
    shared_deferred_owned(cs)
}

fn expect_deferred(off: &[OCall], on: &[OCall]) {
    let so = expect_joined(off);
    let sn = expect_joined(on);
    for r in &sn {
        assert!(so.contains(r), "new shared role {r}");
    }
}

fn is_exchange(c: &OCall) -> bool {
    c.glue && c.name.starts_with("glue.exchange")
}

fn expect_held(cs: &[OCall], held: &[OCall]) -> usize {
    assert_eq!(cs.len(), held.len());
    let (mut i, mut j) = (0usize, 0usize);
    loop {
        while i < cs.len() && cs[i].defer_side {
            i += 1;
        }
        while j < held.len() && held[j].defer_side {
            j += 1;
        }
        if i == cs.len() || j == held.len() {
            break;
        }
        assert!(
            same_call(&cs[i], &held[j]) && cs[i].defer_join == held[j].defer_join,
            "main call {i} ({}) vs held {j} ({})",
            cs[i].name,
            held[j].name
        );
        i += 1;
        j += 1;
    }
    assert!(i == cs.len() && j == held.len());
    let (mut di, mut dj) = (0usize, 0usize);
    let mut at_exchange = 0usize;
    loop {
        while di < cs.len() && !cs[di].defer_side {
            di += 1;
        }
        while dj < held.len() && !held[dj].defer_side {
            dj += 1;
        }
        if di == cs.len() || dj == held.len() {
            break;
        }
        assert!(same_call(&cs[di], &held[dj]));
        assert!(dj >= di);
        let next = &held[dj + 1];
        assert!(
            is_exchange(next) || next.defer_join,
            "deferred launch at {di} -> {dj}, followed by {}",
            next.name
        );
        if is_exchange(next) {
            at_exchange += 1;
        }
        di += 1;
        dj += 1;
    }
    assert!(di == cs.len() && dj == held.len());
    assert!(expect_joined(cs).is_empty());
    assert!(expect_joined(held).is_empty());
    at_exchange
}

/// Mirrors `mhc_pfdec_test.zig:315`: DSpark passes (1 and 4 slots) take
/// PFDEC at their in-place boundaries too; MHC_DEFER joins there.
#[test]
fn mhc_pfdec_dspark_passes_take_pfdec_at_their_in_place_boundaries() {
    let w = widths();
    let cfg = Config::default();
    for deferred in [true, false] {
        for rows in [1i64, 17] {
            for slots in [1i64, 4] {
                let off = emit_pass_slots(
                    &cfg,
                    &w,
                    served_options(1 << 20, 0, deferred),
                    cfg.dspark_block as i64,
                    slots,
                    4,
                )
                .unwrap();
                let on = emit_pass_slots(
                    &cfg,
                    &w,
                    served_options(1 << 20, rows, deferred),
                    cfg.dspark_block as i64,
                    slots,
                    4,
                )
                .unwrap();
                let pf = slots * i64::from(cfg.dspark_block) >= rows;
                let sites = expect_swap(&off, &on, pf, deferred);
                assert_eq!(sites, if pf { 2 * cfg.mtp_layers as usize } else { 0 });
                if pf {
                    assert_eq!(mixing_sites(&on), 0);
                }
                if deferred {
                    expect_deferred(&off, &on);
                }
            }
        }
    }
}

/// Mirrors `mhc_pfdec_test.zig:414`: DSpark passes (1 and 4 slots) keep their
/// calls under MHC_DEFER_AT=exchange, each deferred launch later and joined.
#[test]
fn mhc_defer_at_exchange_dspark_passes_keep_their_calls_each_deferred_later_and_joined() {
    let w = widths();
    let cfg = Config::default();
    for pf in [0i64, 1, 17] {
        for slots in [1i64, 4] {
            let o = served_options(1 << 20, pf, true);
            let mut oh = o;
            oh.mhc_defer_hold = true;
            let cs = emit_pass_slots(&cfg, &w, o, cfg.dspark_block as i64, slots, 4).unwrap();
            let held = emit_pass_slots(&cfg, &w, oh, cfg.dspark_block as i64, slots, 4).unwrap();
            let _ = expect_held(&cs, &held);
        }
    }
}

// -- emit_pins_test.zig:41 DSpark call fingerprint ---------------------------------

fn json_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn json_key(out: &mut String, key: &str) {
    json_string(out, key);
    out.push(':');
}

fn dt_name(dt: Dt) -> &'static str {
    match dt {
        Dt::Bf16 => "bf16",
        Dt::F16 => "f16",
        Dt::F32 => "f32",
        Dt::F64 => "f64",
        Dt::I8 => "i8",
        Dt::U8 => "u8",
        Dt::I16 => "i16",
        Dt::I32 => "i32",
        Dt::I64 => "i64",
        Dt::Bool => "bool",
    }
}

fn json_float(out: &mut String, v: f64) {
    if v == 0.0 {
        out.push('0');
        return;
    }
    if v.fract() == 0.0 && v.abs() < 1e16 {
        out.push_str(&format!("{}", v as i64));
        return;
    }
    out.push_str(&format!("{v}"));
}

fn json_ints(out: &mut String, xs: &[i64]) {
    out.push('[');
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&x.to_string());
    }
    out.push(']');
}

fn json_tensor(out: &mut String, t: &crate::block_window::OTensor) {
    out.push('{');
    json_key(out, "role");
    out.push('{');
    match &t.role {
        ORole::Weight(w) => {
            json_key(out, "weight");
            json_string(out, w);
        }
        ORole::Buf(b) => {
            json_key(out, "buf");
            json_string(out, b);
        }
        ORole::Empty => {
            json_key(out, "empty");
            out.push_str("{}");
        }
    }
    out.push('}');
    out.push(',');
    json_key(out, "dt");
    json_string(out, dt_name(t.dt));
    out.push(',');
    json_key(out, "shape");
    json_ints(out, &t.shape);
    out.push(',');
    json_key(out, "stride");
    json_ints(out, &t.stride);
    out.push(',');
    json_key(out, "offset");
    out.push_str(&t.offset.to_string());
    out.push('}');
}

fn json_arg(out: &mut String, a: &OArg) {
    out.push('{');
    match a {
        OArg::T(t) => {
            json_key(out, "t");
            json_tensor(out, t);
        }
        OArg::I(v) => {
            json_key(out, "i");
            out.push_str(&v.to_string());
        }
        OArg::F(v) => {
            json_key(out, "f");
            json_float(out, *v);
        }
        OArg::B(v) => {
            json_key(out, "b");
            out.push_str(if *v { "true" } else { "false" });
        }
        OArg::None => {
            json_key(out, "none");
            out.push_str("{}");
        }
        OArg::List(items) => {
            json_key(out, "list");
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_arg(out, x);
            }
            out.push(']');
        }
        OArg::OpaqueTable(t) => {
            json_key(out, "opaque_table");
            json_tensor(out, t);
        }
    }
    out.push('}');
}

fn json_call(out: &mut String, c: &OCall) {
    out.push('{');
    json_key(out, "triton");
    out.push_str(if c.triton { "true" } else { "false" });
    out.push(',');
    json_key(out, "glue");
    out.push_str(if c.glue { "true" } else { "false" });
    out.push(',');
    json_key(out, "begin");
    json_string(
        out,
        match c.begin {
            Begin::None => "none",
            Begin::Window => "window",
            Begin::Layer => "layer",
        },
    );
    out.push(',');
    json_key(out, "name");
    json_string(out, &c.name);
    out.push(',');
    json_key(out, "grid");
    json_ints(out, &c.grid);
    out.push(',');
    json_key(out, "args");
    out.push('[');
    for (i, x) in c.args.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        json_key(out, "name");
        json_string(out, &x.name);
        out.push(',');
        json_key(out, "arg");
        json_arg(out, &x.arg);
        out.push('}');
    }
    out.push(']');
    for (key, v) in [("side", c.side), ("fork", c.fork), ("join", c.join)] {
        out.push(',');
        json_key(out, key);
        out.push_str(if v { "true" } else { "false" });
    }
    for (key, v) in [("mark", c.mark), ("wait", c.wait)] {
        out.push(',');
        json_key(out, key);
        out.push_str(&v.to_string());
    }
    for (key, v) in [("defer_side", c.defer_side), ("defer_join", c.defer_join)] {
        out.push(',');
        json_key(out, key);
        out.push_str(if v { "true" } else { "false" });
    }
    out.push('}');
}

fn add_calls(h: &mut Sha256, cs: &[OCall]) {
    let mut s = String::new();
    s.push('[');
    for (i, c) in cs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        json_call(&mut s, c);
    }
    s.push(']');
    h.update(s.as_bytes());
}

/// Mirrors `emit_pins_test.zig:41`: worlds one, two and four keep the DSpark
/// calls' main fingerprint.
#[test]
fn worlds_one_two_and_four_dspark_calls_keep_their_main_fingerprint() {
    let cfg = Config::default();
    let mut h = Sha256::new();
    for world in [1u32, 2, 4] {
        for rank in 0..world {
            for rows in [1i64, 17, 64] {
                let mut w = widths_pins();
                let k2 = w.k2("L40.attn.wkv").unwrap();
                w.dense.insert("dspark.main_proj".to_owned(), k2);
                let o = Options {
                    world,
                    rank,
                    ..Options::default()
                };
                add_calls(&mut h, &emit_ingest(&cfg, &w, o, rows, 0).unwrap());
                add_calls(
                    &mut h,
                    &emit_pass(&cfg, &w, o, i64::from(cfg.dspark_block)).unwrap(),
                );
            }
        }
    }
    let digest = format!("{:x}", h.finalize());
    assert_eq!(
        digest,
        "d82f43080a0b8260f2e20fefee04e25d90e36c7cc8f7b0e3141faac4c08f4da5"
    );
}

// -- port-added walks over the new prefill emitters ------------------------------

/// Port-added: `emitMulti` validates spans and emits both segments' calls;
/// `emitReplay` refuses no layers and emits encoder/decoder passes; `emitTbo`
/// keeps its gates and produces the copied carry and closing join.
#[test]
fn port_added_prefill_multi_replay_and_tbo_gates_and_structure() {
    let cfg = Config::default();
    let w = widths_pins();
    let o = Options::default();
    assert!(emit_multi(&cfg, &w, o, &[0], &[], Part::Whole).is_err());
    assert!(
        emit_multi(
            &cfg,
            &w,
            o,
            &[0],
            &[Span {
                slot: 0,
                start: 0,
                n: 8,
                row0: 0,
                cnt0: 0,
            }],
            Part::Whole
        )
        .is_err()
    );
    let cs = emit_multi(
        &cfg,
        &w,
        o,
        &[0],
        &[
            Span {
                slot: 0,
                start: 0,
                n: 17,
                row0: 0,
                cnt0: 0,
            },
            Span {
                slot: 1,
                start: 128,
                n: 17,
                row0: 0,
                cnt0: 0,
            },
        ],
        Part::Whole,
    )
    .unwrap();
    assert_eq!(cs.iter().filter(|c| c.name == "glue.pf_seg").count(), 3);
    assert!(emit_replay(&cfg, &w, o, &[], 64, 0, Part::Encoder).is_err());
    let enc: Vec<u32> = (0..21).collect();
    let replay = emit_replay(&cfg, &w, o, &[2], 32, 0, Part::Encoder).unwrap();
    assert!(replay.iter().any(|c| c.name == "glue.ced_stash"));

    // own_calls namespaces scratch roles only, leaving state roles.
    assert_eq!(crate::block_prefill::own_role("L.x", "b~"), "L.b~x");
    assert_eq!(crate::block_prefill::own_role("s.ex.z", "b~"), "s.b~ex.z");
    assert_eq!(crate::block_prefill::own_role("s.kv.pt", "b~"), "s.kv.pt");
    let renamed = own_calls_owned(&cs, "b~", None);
    assert_eq!(renamed.len(), cs.len());

    let mut to = Options {
        gm_v2: crate::knob_types::GmMode::One,
        branches: true,
        pf_tbo: true,
        limit: 1 << 16,
        rope_rows: (1 << 16) + 2048,
        ..Options::default()
    };
    assert!(emit_tbo(&cfg, &w, to, &enc, 496, 2048, 0).is_err());
    assert!(emit_tbo(&cfg, &w, to, &enc, 512, 512, 1).is_err());
    let pair = emit_tbo(&cfg, &w, to, &enc, 512, 512, 0).unwrap();
    let last = pair.last().unwrap();
    assert_eq!(last.name, "glue.tbo_join");
    assert!(last.join);
    assert!(pair.iter().any(|c| c.name == "glue.copy_rows" && !c.side));
    assert!(pair.iter().any(|c| c.side && c.fork));
    to.pf_tbo = false;
    assert!(emit_tbo(&cfg, &w, to, &enc, 512, 512, 0).is_err());
}
