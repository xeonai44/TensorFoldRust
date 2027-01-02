//! Host walks over the prefill emitter's overlap/TBO/4K programs: mirrors
//! the emitter-driven walks of `pfovl_test.zig` (`:69`, `:186`, `:301`,
//! `:360`) and `pftbo_test.zig` (`:96`, `:183`, `:224`). The reader halves
//! are mirrored in `serve_knobs.rs` / `forward_prefill.rs`.

use crate::block::{Options, Widths};
use crate::block_calls::Dt;
use crate::block_prefill::{OWN_SCRATCH, Part};
use crate::block_prefill_window::{
    emit_prefill, emit_replay, emit_tbo, finish_moe_output, prepare_routed,
};
use crate::block_window::{Emitter, OArg, OCall, ORole, shared_owned};
use crate::buffers::Plan;
use crate::config::Config;
use crate::forward_prefill::{K4_TAG, k4_options, tbo_role, ws_pair_owned};
use crate::knob_types::GmMode;
use crate::widths_listing::{parse_dense, parse_experts};

fn widths() -> Widths {
    let mut w = Widths::default();
    parse_dense(&mut w, include_str!("../fixtures/dense-k2.txt")).unwrap();
    parse_experts(&mut w, include_str!("../fixtures/expert-k2.txt")).unwrap();
    w
}

fn role_of_arg(a: &OArg) -> &str {
    match a {
        OArg::T(t) | OArg::OpaqueTable(t) => match &t.role {
            ORole::Buf(b) | ORole::Weight(b) => b,
            ORole::Empty => "",
        },
        _ => "",
    }
}

fn count(cs: &[OCall], name: &str) -> usize {
    cs.iter().filter(|c| c.name == name).count()
}

fn named<'a>(c: &'a OCall, name: &str) -> &'a OArg {
    &c.args
        .iter()
        .find(|x| x.name == name)
        .unwrap_or_else(|| panic!("{}: no argument {name}", c.name))
        .arg
}

fn tensor_of(a: &OArg) -> &crate::block_window::OTensor {
    match a {
        OArg::T(t) | OArg::OpaqueTable(t) => t,
        _ => panic!("not a tensor"),
    }
}

fn int_of(a: &OArg) -> i64 {
    match a {
        OArg::I(v) => *v,
        _ => panic!("not an int"),
    }
}

// -- pfovl_test.zig:69 TF_DSV41_PF_OVERLAP on the prefill emitter -------------

fn is_pieced(c: &OCall) -> bool {
    if c.name.starts_with("glue.exchange") {
        return true;
    }
    if c.name == "glue.swiglu" || c.name == "tensorfold_exl3_experts_v1.combine_add" {
        return true;
    }
    for x in &c.args {
        if let OArg::T(t) = &x.arg {
            let r = match &t.role {
                ORole::Buf(b) | ORole::Weight(b) => b.as_str(),
                ORole::Empty => continue,
            };
            for w in [".attn.wo_a.", ".attn.wo_b", ".shared.0."] {
                if r.contains(w) {
                    return true;
                }
            }
        }
    }
    false
}

fn pieces_check(cs: &[OCall], n: i64, k: i64, d: i64) {
    let mut next: i64 = 0;
    let mut seen: i64 = 0;
    for (idx, c) in cs.iter().enumerate() {
        if c.name != "glue.exchange_rows" {
            continue;
        }
        let send = tensor_of(&c.args[0].arg);
        let into = tensor_of(&c.args[1].arg);
        let r0 = int_of(&c.args[2].arg);
        let m = send.shape[0];
        assert_eq!(next, r0);
        assert_eq!(0, r0.rem_euclid(16));
        assert_eq!(r0 * d * 2, send.offset);
        assert_eq!(into.shape, vec![2, n, d]);
        let tmp = tensor_of(&c.args[3].arg);
        assert_eq!(role_of_arg(&c.args[3].arg), "L.xrows");
        assert_eq!(tmp.shape, vec![2, m, d]);
        seen += 1;
        let last = seen.rem_euclid(k) == 0;
        assert_eq!(!last, c.side);
        assert_eq!(!last, c.fork);
        assert_eq!(last, c.join);
        let prev = &cs[idx - 1];
        let send_role = role_of_arg(&c.args[0].arg);
        let out = prev
            .args
            .iter()
            .find_map(|x| match &x.arg {
                OArg::T(t) if matches!(&t.role, ORole::Buf(b) if b == send_role) => Some(t),
                _ => None,
            })
            .expect("producer writes the exchange's send role");
        assert_eq!(send.offset, out.offset);
        assert_eq!(m, out.shape[0]);
        next = if last { 0 } else { r0 + m };
        if last {
            assert_eq!(n, r0 + m);
        }
    }
}

/// Mirrors `pfovl_test.zig:69`: k row pieces behind their producers, disjoint
/// rows across streams, every other call unchanged; fewer than 256 rows a
/// piece or no side stream keeps the knob-off program.
#[test]
fn tf_dsv41_pf_overlap_on_prefill_emitter_pieces_exchanges_behind_producers() {
    let cfg = Config::default();
    let w = widths();
    let layers = [1u32, 2, 3];
    let d = i64::from(cfg.hidden);
    let base = Options {
        gm_v2: GmMode::One,
        branches: true,
        limit: 1 << 16,
        rope_rows: (1 << 16) + 2048,
        ..Options::default()
    };
    let big = Options {
        pf4k: true,
        prefill_rows: 4096,
        ..base
    };
    for (n, o) in [(2048i64, base), (1024, base), (4096, big)] {
        for k in [2i64, 4] {
            let on_o = Options { pf_overlap: k, ..o };
            let off = emit_prefill(&cfg, &w, o, &layers, n, 0, false).unwrap();
            let on = emit_prefill(&cfg, &w, on_o, &layers, n, 0, false).unwrap();
            let (mut i, mut j) = (0usize, 0usize);
            loop {
                while i < off.len() && is_pieced(&off[i]) {
                    i += 1;
                }
                while j < on.len() && is_pieced(&on[j]) {
                    j += 1;
                }
                if i == off.len() || j == on.len() {
                    break;
                }
                assert_eq!(off[i].name, on[j].name);
                assert_eq!(off[i].args.len(), on[j].args.len());
                i += 1;
                j += 1;
            }
            let xs = count(&off, "glue.exchange");
            assert_eq!(xs, 2 * layers.len());
            assert_eq!(0, count(&on, "glue.exchange"));
            assert_eq!(xs * k as usize, count(&on, "glue.exchange_rows"));
            assert_eq!(
                count(&off, "tensorfold_exl3_linear_v4.rot_in")
                    + (k as usize - 1) * layers.len() * (4 + 1 + 3),
                count(&on, "tensorfold_exl3_linear_v4.rot_in")
            );
            assert_eq!(
                k as usize * count(&off, "tensorfold_exl3_experts_v1.combine_add"),
                count(&on, "tensorfold_exl3_experts_v1.combine_add")
            );
            let sh = shared_owned(&on).unwrap();
            for r in &sh {
                assert!(r == "L.part" || r == "L.moe16", "shared role {r}");
            }
            assert_eq!(sh.len(), 2);
            assert_eq!(0, shared_owned(&off).unwrap().len());
            pieces_check(&on, n, k, d);
        }
        // fewer than 256 rows a piece, or no side stream: the knob-off program
        let mut o8 = o;
        o8.pf_overlap = 8;
        let mut o4 = o;
        o4.pf_overlap = 4;
        o4.branches = false;
        for cand in [o8, o4] {
            if cand.pf_overlap == 8 && n >= 8 * 256 {
                continue;
            }
            let off = emit_prefill(&cfg, &w, o, &layers, n, 0, false).unwrap();
            let same = emit_prefill(&cfg, &w, cand, &layers, n, 0, false).unwrap();
            assert_eq!(off.len(), same.len());
            for (x, y) in off.iter().zip(&same) {
                assert_eq!(x.name, y.name);
            }
        }
    }
}

// -- pfovl_test.zig:186 TF_DSV41_PF_OVERLAP_SITE on the prefill emitter --------

fn is_site(c: &OCall) -> bool {
    c.name == "tf_dsv41_mhc_pf_v1.run" || c.name == "_finish_k"
}

fn site_pieces(cs: &[OCall], n: i64, k: i64, d: i64) {
    let mut xp: i64 = 0;
    let mut sp: i64 = 0;
    let mut rows = [[0i64; 2]; 8];
    let mut sites: usize = 0;
    for (idx, c) in cs.iter().enumerate() {
        if c.name == "glue.exchange_rows" {
            assert_eq!(0, sp);
            let r0 = int_of(&c.args[2].arg);
            let m = tensor_of(&c.args[0].arg).shape[0];
            rows[xp as usize] = [r0, m];
            let tail = idx + 1 == cs.len();
            if tail && xp + 1 == k {
                assert!(!c.side && !c.fork && c.join && c.mark == 0);
            } else {
                assert!(c.side && c.fork && !c.join);
                assert_eq!(xp as u8 + 1, c.mark);
            }
            xp += 1;
            if xp == k {
                xp = 0;
            }
            continue;
        }
        assert_eq!(0, c.mark);
        if c.name == "tf_dsv41_mhc_pf_v1.run" {
            let r = int_of(&c.args[10].arg);
            if r == n {
                continue; // a whole site (the first block's)
            }
            let row = rows[sp as usize];
            assert_eq!(row[1], r);
            assert_eq!(row[0] * 4 * d * 2, tensor_of(&c.args[0].arg).offset);
            let g = tensor_of(&c.args[2].arg);
            assert_eq!(g.shape, vec![2, row[1], d]);
            assert_eq!(g.stride, vec![n * d, d, 1]);
            assert_eq!(row[0] * d * 2, g.offset);
            let last = sp + 1 == k;
            assert_eq!(last, c.join);
            assert_eq!(if last { 0 } else { sp as u8 + 1 }, c.wait);
            let fin = &cs[idx + 1];
            assert_eq!(fin.name, "_finish_k");
            assert_eq!(fin.grid[0], row[1]);
            for x in &fin.args {
                if x.name == "OUT" {
                    assert_eq!(row[0] * d * 2, tensor_of(&x.arg).offset);
                }
            }
            sp += 1;
            if sp == k {
                sp = 0;
                sites += 1;
            }
            continue;
        }
        assert_eq!(0, c.wait);
    }
    assert_eq!(0, sp);
    assert!(sites > 0);
}

/// Mirrors `pfovl_test.zig:186`: every exchange piece on the side with its
/// mark, the next boundary site in the same row pieces after its piece, every
/// other call unchanged; without PF_OVERLAP the program is knob-off.
#[test]
fn tf_dsv41_pf_overlap_site_on_prefill_emitter_marks_and_pieces_sites() {
    let cfg = Config::default();
    let w = widths();
    let layers = [1u32, 2, 3];
    let d = i64::from(cfg.hidden);
    let base = Options {
        gm_v2: GmMode::One,
        branches: true,
        limit: 1 << 16,
        rope_rows: (1 << 16) + 2048,
        ..Options::default()
    };
    let big = Options {
        pf4k: true,
        prefill_rows: 4096,
        ..base
    };
    for (n, o) in [(2048i64, base), (4096, big)] {
        for k in [2i64, 4] {
            let ov_o = Options { pf_overlap: k, ..o };
            let on_o = Options {
                pf_overlap_site: true,
                ..ov_o
            };
            let ov = emit_prefill(&cfg, &w, ov_o, &layers, n, 0, false).unwrap();
            let on = emit_prefill(&cfg, &w, on_o, &layers, n, 0, false).unwrap();
            let (mut i, mut j) = (0usize, 0usize);
            loop {
                while i < ov.len() && is_site(&ov[i]) {
                    i += 1;
                }
                while j < on.len() && is_site(&on[j]) {
                    j += 1;
                }
                if i == ov.len() || j == on.len() {
                    break;
                }
                assert_eq!(ov[i].name, on[j].name);
                assert_eq!(ov[i].args.len(), on[j].args.len());
                i += 1;
                j += 1;
            }
            assert_eq!(ov.len() - i, on.len() - j);
            let sites = 2 * layers.len() - 1;
            let kk = k as usize;
            assert_eq!(
                count(&ov, "tf_dsv41_mhc_pf_v1.run") + (kk - 1) * sites,
                count(&on, "tf_dsv41_mhc_pf_v1.run")
            );
            assert_eq!(
                count(&ov, "_finish_k") + (kk - 1) * sites,
                count(&on, "_finish_k")
            );
            site_pieces(&on, n, k, d);
            let sh = shared_owned(&on).unwrap();
            for r in &sh {
                assert!(
                    r == "L.part" || r == "L.moe16" || r == "L.recv.attn" || r == "L.recv.moe",
                    "shared role {r}"
                );
            }
            assert_eq!(4, sh.len());
        }
    }
    let o = Options {
        pf_overlap_site: true,
        ..base
    };
    let off = emit_prefill(&cfg, &w, base, &layers, 2048, 0, false).unwrap();
    let same = emit_prefill(&cfg, &w, o, &layers, 2048, 0, false).unwrap();
    assert_eq!(off.len(), same.len());
    for (x, y) in off.iter().zip(&same) {
        assert_eq!(x.name, y.name);
        assert!(!y.side && y.mark == 0 && y.wait == 0);
    }
}

// -- pfovl_test.zig:301 TF_DSV41_MHC_SITE_ROWS emitter half ---------------------

/// Mirrors the emitter half of `pfovl_test.zig:301`: every boundary site in
/// row pieces on the main stream, every other call unchanged (the reader half
/// is in `forward_prefill.rs`).
#[test]
fn tf_dsv41_mhc_site_rows_emitter_pieces_boundary_sites_on_main_stream() {
    let cfg = Config::default();
    let w = widths();
    let layers = [1u32, 2, 3];
    let d = i64::from(cfg.hidden);
    let base = Options {
        gm_v2: GmMode::One,
        limit: 1 << 16,
        rope_rows: (1 << 16) + 2048,
        ..Options::default()
    };
    let big = Options {
        pf4k: true,
        prefill_rows: 4096,
        ..base
    };
    for (n, o) in [(2048i64, base), (4096, big)] {
        let on_o = Options {
            mhc_site_rows: 512,
            ..o
        };
        let off = emit_prefill(&cfg, &w, o, &layers, n, 0, false).unwrap();
        let on = emit_prefill(&cfg, &w, on_o, &layers, n, 0, false).unwrap();
        let (mut i, mut j) = (0usize, 0usize);
        loop {
            while i < off.len() && is_site(&off[i]) {
                i += 1;
            }
            while j < on.len() && is_site(&on[j]) {
                j += 1;
            }
            if i == off.len() || j == on.len() {
                break;
            }
            assert_eq!(off[i].name, on[j].name);
            i += 1;
            j += 1;
        }
        assert_eq!(off.len() - i, on.len() - j);
        let k = n / 512;
        let sites = 2 * layers.len() - 1;
        assert_eq!(
            count(&off, "tf_dsv41_mhc_pf_v1.run") + (k as usize - 1) * sites,
            count(&on, "tf_dsv41_mhc_pf_v1.run")
        );
        assert_eq!(
            count(&off, "_finish_k") + (k as usize - 1) * sites,
            count(&on, "_finish_k")
        );
        let mut next: i64 = 0;
        for (idx, c) in on.iter().enumerate() {
            assert!(!c.side && !c.fork && c.wait == 0 && c.mark == 0);
            if c.name != "tf_dsv41_mhc_pf_v1.run" {
                continue;
            }
            let r = int_of(&c.args[10].arg);
            if r == n {
                continue;
            }
            assert_eq!(512, r);
            assert_eq!(next * 4 * d * 2, tensor_of(&c.args[0].arg).offset);
            assert_eq!(next * d * 2, tensor_of(&c.args[2].arg).offset);
            for x in &on[idx + 1].args {
                if x.name == "OUT" {
                    assert_eq!(next * d * 2, tensor_of(&x.arg).offset);
                }
            }
            next += r;
            if next == n {
                next = 0;
            }
        }
        assert_eq!(0, next);
    }
}

// -- pfovl_test.zig:360 combine_add fallback -----------------------------------

/// Mirrors `pfovl_test.zig:360`: `combine_add` falls back to `combine` +
/// `moe_sum` when hidden is not divisible by 4.
#[test]
fn combine_add_falls_back_to_combine_and_moe_sum_when_hidden_is_not_divisible_by_4() {
    let w = widths();
    for d in [6i64, 8] {
        let cfg = Config {
            hidden: d as u32,
            ..Config::default()
        };
        let mut e = Emitter::new(&cfg, &w, Options::default(), 16, 0);
        let y = e.buf("s.ex.z".to_owned(), Dt::F32, &[128, d]).unwrap();
        let w6 = e.buf("L.gm.wts".to_owned(), Dt::F32, &[16, 8]).unwrap();
        let sy = e.buf("L.sh.y".to_owned(), Dt::F32, &[16, d]).unwrap();
        let part = e.buf("L.moe16".to_owned(), Dt::Bf16, &[16, d]).unwrap();
        let routed = prepare_routed(&mut e, &y, &w6, 16, d, 8).unwrap();
        finish_moe_output(&mut e, routed.as_ref(), &y, &w6, &sy, &part, 16, d, 8).unwrap();
        let cs = e.out;
        if d.rem_euclid(4) == 0 {
            assert_eq!(0, count(&cs, "tensorfold_exl3_experts_v1.combine"));
            assert_eq!(0, count(&cs, "glue.moe_sum"));
            assert_eq!(1, count(&cs, "tensorfold_exl3_experts_v1.combine_add"));
        } else {
            assert_eq!(1, count(&cs, "tensorfold_exl3_experts_v1.combine"));
            assert_eq!(1, count(&cs, "glue.moe_sum"));
            assert_eq!(0, count(&cs, "tensorfold_exl3_experts_v1.combine_add"));
        }
    }
}

// -- pftbo_test.zig:96 TF_DSV41_PF_TBO on the emitter ---------------------------

fn role_buf(a: &OArg) -> Option<&str> {
    match a {
        OArg::T(t) | OArg::OpaqueTable(t) => match &t.role {
            ORole::Buf(b) => Some(b),
            _ => None,
        },
        _ => None,
    }
}

fn arg_tag(a: &OArg) -> u8 {
    match a {
        OArg::T(_) => 0,
        OArg::I(_) => 1,
        OArg::F(_) => 2,
        OArg::B(_) => 3,
        OArg::None => 4,
        OArg::List(_) => 5,
        OArg::OpaqueTable(_) => 6,
    }
}

fn same_call(x: &OCall, y: &OCall, b_side: bool) {
    assert_eq!(x.name, y.name);
    assert_eq!(x.grid, y.grid);
    assert_eq!(x.args.len(), y.args.len());
    for (p, q) in x.args.iter().zip(&y.args) {
        assert_eq!(p.name, q.name);
        assert_eq!(arg_tag(&p.arg), arg_tag(&q.arg));
        if let Some(r) = role_buf(&p.arg) {
            let want = if b_side { tbo_role(r) } else { r.to_owned() };
            assert_eq!(Some(want.as_str()), role_buf(&q.arg));
            let pt = tensor_of(&p.arg);
            let qt = tensor_of(&q.arg);
            assert_eq!(pt.offset, qt.offset);
            assert_eq!(pt.shape, qt.shape);
        } else if let OArg::I(v) = p.arg {
            assert!(matches!(q.arg, OArg::I(w) if w == v));
        }
    }
}

fn constant_table(r: &str) -> bool {
    if r == "s.pf.had" || r == "s.kv.pt" || r == "s.kv.ct" {
        return true;
    }
    if r.starts_with("s.rope.") {
        return true;
    }
    for s in [".lanes", ".T", ".fn16"] {
        if r.ends_with(s) {
            return true;
        }
    }
    if r.starts_with("s.L") {
        for s in [".gm.", ".ex.tp_", ".pf."] {
            if r.contains(s) {
                return true;
            }
        }
    }
    false
}

fn source_rows(cfg: &Config, r: &str) -> bool {
    let pre = if r.starts_with("s.kv.comp.L") {
        "s.kv.comp.L"
    } else if r.starts_with("s.L") {
        "s.L"
    } else {
        return false;
    };
    let rest = &r[pre.len()..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return false;
    }
    let Ok(layer) = rest[..end].parse::<u32>() else {
        return false;
    };
    if !cfg.is_kv_source(layer) {
        return false;
    }
    pre.len() == "s.kv.comp.L".len() || &rest[end..] == ".comp.v" || &rest[end..] == ".comp.s"
}

/// Mirrors `pftbo_test.zig:96`: A's program on main, B's renamed on the side
/// half a layer behind, forks, carries, joins; refusals.
#[test]
fn tf_dsv41_pf_tbo_on_emitter_main_and_side_streams_forks_carries_joins() {
    let cfg = Config::default();
    let w = widths();
    let enc: Vec<u32> = (0..21).collect();
    let o = Options {
        gm_v2: GmMode::One,
        branches: true,
        pf_tbo: true,
        limit: 1 << 16,
        rope_rows: (1 << 16) + 2048,
        ..Options::default()
    };
    for (na, nb, start) in [(2048i64, 2048, 0), (1504, 1505, 6144), (512, 512, 40000)] {
        let pair = emit_tbo(&cfg, &w, o, &enc, na, nb, start).unwrap();
        let pa = emit_replay(&cfg, &w, o, &enc, na, start, Part::Encoder).unwrap();
        let pb = emit_replay(&cfg, &w, o, &enc, nb, start + na, Part::Encoder).unwrap();
        let (mut ia, mut ib) = (0usize, 0usize);
        let mut carries = 0usize;
        let mut joins = 0usize;
        let mut b_started = false;
        for (k, c) in pair.iter().enumerate() {
            if c.name == "glue.copy_rows" {
                assert!(!c.side);
                let src = tensor_of(&c.args[0].arg);
                assert_eq!((na - 1) * 2 * i64::from(cfg.head_dim) * 4, src.offset);
                let dst = role_buf(&c.args[1].arg).unwrap();
                assert!(
                    dst.starts_with("s.L") && dst.ends_with(".carry"),
                    "carry dst {dst}"
                );
                carries += 1;
                continue;
            }
            if c.name == "glue.tbo_join" {
                assert!(c.join && k + 1 == pair.len());
                continue;
            }
            if c.join {
                joins += 1;
            }
            if c.side {
                if !b_started {
                    assert!(c.fork);
                }
                b_started = true;
                same_call(&pb[ib], c, true);
                ib += 1;
            } else {
                while pa[ia].name == "glue.ced_stash" {
                    ia += 1;
                }
                same_call(&pa[ia], c, false);
                ia += 1;
            }
            for x in &c.args {
                if let Some(r) = role_buf(&x.arg) {
                    let renamed = r.contains("b~");
                    assert_eq!(renamed, renamed && c.side, "role {r}");
                }
            }
        }
        while ia < pa.len() && pa[ia].name == "glue.ced_stash" {
            ia += 1;
        }
        assert_eq!(pa.len(), ia);
        assert_eq!(pb.len(), ib);
        let r2 = enc
            .iter()
            .filter(|&&l| cfg.is_kv_source(l) && cfg.compress_ratio(l) == 2)
            .count();
        assert!(r2 > 0);
        assert_eq!(r2, carries);
        assert_eq!(1, joins);
        for (k, c) in pair.iter().enumerate() {
            if c.name == "glue.copy_rows" {
                assert!(pair[k + 1].side && pair[k + 1].fork);
            }
        }
        let sh = shared_owned(&pair).unwrap();
        for r in &sh {
            assert!(
                constant_table(r) || source_rows(&cfg, r),
                "shared across the streams: {r}"
            );
        }
    }
    // refused: a micro-batch under 512 rows, odd boundary, no side stream, TBO off
    assert!(emit_tbo(&cfg, &w, o, &enc, 496, 2048, 0).is_err());
    assert!(emit_tbo(&cfg, &w, o, &enc, 2048, 2048, 1).is_err());
    let off = Options {
        branches: false,
        ..o
    };
    assert!(emit_tbo(&cfg, &w, off, &enc, 2048, 2048, 0).is_err());
    let off = Options { pf_tbo: false, ..o };
    assert!(emit_tbo(&cfg, &w, off, &enc, 2048, 2048, 0).is_err());
}

// -- pftbo_test.zig:183 TBO pair adds no byte to the forward's plan ------------

/// Mirrors `pftbo_test.zig:183`: 2K pairs keep A's roles and put B's in the
/// workspace, 4K pairs put both there; no byte added, own scratch stays out.
#[test]
fn a_tbo_pair_adds_no_byte_to_the_forwards_plan() {
    let cfg = Config::default();
    let w = widths();
    let enc: Vec<u32> = (0..21).collect();
    let base = Options {
        gm_v2: GmMode::One,
        branches: true,
        pf_tbo: true,
        limit: 1 << 20,
        rope_rows: (1 << 20) + 2048,
        index_budget: 64 << 20,
        taps: true,
        ..Options::default()
    };
    let mut p2 = Plan::default();
    for start in [0i64, (1 << 20) - 4096 - 1] {
        let cs = emit_replay(&cfg, &w, base, &enc, 2048, start + 2048, Part::Encoder).unwrap();
        p2.add_owned(&cs).unwrap();
    }
    for k4 in [false, true] {
        let o = if k4 { k4_options(base) } else { base };
        let seg: i64 = if k4 { 4096 } else { 2048 };
        let mut pp = Plan::default();
        let pair_cs = emit_tbo(&cfg, &w, o, &enc, seg, seg, 8192).unwrap();
        let pair = ws_pair_owned(&pair_cs, k4);
        pp.add_owned(&pair).unwrap();
        let mut own: u64 = 0;
        for (k, v) in &pp.sizes {
            if k.contains(K4_TAG) {
                own += *v;
                continue;
            }
            assert!(!k.contains("b~"), "unrenamed B role {k}");
            let b = p2
                .sizes
                .get(k)
                .unwrap_or_else(|| panic!("pair reads a role the 2K plan does not hold: {k}"));
            assert!(*v <= *b, "pair needs {k} at {v}, the 2K plan holds {b}");
            if k4 {
                for sc in OWN_SCRATCH {
                    assert!(!k.starts_with(sc), "4K pair keeps forward scratch {k}");
                }
            }
        }
        assert!(pp.sizes.get("s.k4~b~ex.z").unwrap() >= &((seg * 6 * 5120 * 4) as u64));
        assert_eq!(pp.sizes.contains_key("s.k4~ex.z"), k4);
        assert!(own > 1 << 29);
        for c in &pair {
            if c.name == "glue.copy_rows" {
                assert!(!c.side);
            }
        }
    }
}

// -- pftbo_test.zig:224 TBO with TF_DSV41_PF_4K --------------------------------

/// Mirrors `pftbo_test.zig:224`: 4,096-row micro-batches, each its 4K encoder
/// program (route in two CHUNK launches, x3gm one block).
#[test]
fn tf_dsv41_pf_tbo_with_pf_4k_uses_4k_encoder_programs() {
    let cfg = Config::default();
    let w = widths();
    let enc: Vec<u32> = (0..21).collect();
    let o = k4_options(Options {
        gm_v2: GmMode::One,
        branches: true,
        pf_tbo: true,
        limit: 1 << 16,
        rope_rows: (1 << 16) + 2048,
        ..Options::default()
    });
    let pair = emit_tbo(&cfg, &w, o, &enc, 4096, 4096, 0).unwrap();
    let pa = emit_replay(&cfg, &w, o, &enc, 4096, 0, Part::Encoder).unwrap();
    let pb = emit_replay(&cfg, &w, o, &enc, 4096, 4096, Part::Encoder).unwrap();
    let (mut ia, mut ib) = (0usize, 0usize);
    for c in &pair {
        if c.name == "glue.copy_rows" || c.name == "glue.tbo_join" {
            continue;
        }
        if c.side {
            same_call(&pb[ib], c, true);
            ib += 1;
        } else {
            while pa[ia].name == "glue.ced_stash" {
                ia += 1;
            }
            same_call(&pa[ia], c, false);
            ia += 1;
        }
    }
    assert_eq!(pb.len(), ib);
    let mut gu = 0usize;
    let mut routes = 0usize;
    for c in &pair {
        if c.name == "tf_dsv41_x3gm_v1.gateup2" {
            gu += 1;
        }
        if c.name == "tf_dsv41_router_gemv_v2.route" {
            routes += 1;
        }
    }
    assert_eq!(routes, 2 * gu);
    assert_eq!(
        crate::forward_prefill::pair_split(4096, 8192),
        Some([4096, 4096])
    );
    assert_eq!(
        crate::forward_prefill::pair_split(4096, 6016),
        Some([3008, 3008])
    );
    let _ = named;
}
