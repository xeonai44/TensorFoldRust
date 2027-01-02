//! Host walks over the full decode emitter (`block_window.emit`): mirrors
//! `kx_early_test.zig`, `block_test.zig` and the float/branch/r1 walks.

use std::collections::HashMap;

use crate::block::{Options, Pool, Widths};
use crate::block_window::{OArg, OCall, ORole, OTensor, emit, shared_owned};
use crate::config::Config;
use crate::widths_listing::{parse_dense, parse_experts};

fn widths() -> Widths {
    let mut w = Widths::default();
    parse_dense(&mut w, include_str!("../fixtures/dense-k2.txt")).unwrap();
    parse_experts(&mut w, include_str!("../fixtures/expert-k2.txt")).unwrap();
    w
}

fn tensor_key(t: &OTensor) -> String {
    let role = match &t.role {
        ORole::Weight(r) | ORole::Buf(r) => r.as_str(),
        ORole::Empty => "-",
    };
    format!("{role}@{}", t.offset)
}

fn arg_key(a: &OArg) -> String {
    match a {
        OArg::T(t) | OArg::OpaqueTable(t) => tensor_key(t),
        OArg::I(v) => format!("i{v}"),
        OArg::F(v) => format!("f{}", v.to_bits()),
        OArg::B(v) => format!("b{v}"),
        OArg::None => "none".to_owned(),
        OArg::List(items) => {
            let inner: Vec<String> = items.iter().map(arg_key).collect();
            format!("[{}]", inner.join(","))
        }
    }
}

fn key(c: &OCall) -> String {
    let mut out = String::new();
    out.push_str(&c.name);
    for x in &c.args {
        out.push(' ');
        out.push_str(&arg_key(&x.arg));
    }
    out
}

fn add_owned_plan(plan: &mut crate::buffers::Plan, cs: &[OCall]) {
    fn note(plan: &mut crate::buffers::Plan, a: &OArg) {
        match a {
            OArg::List(items) => {
                for x in items {
                    note(plan, x);
                }
            }
            OArg::T(t) | OArg::OpaqueTable(t) => match &t.role {
                ORole::Buf(r) => {
                    let role_name = match &t.role {
                        ORole::Buf(r) => r.as_str(),
                        _ => "",
                    };
                    let borrowed = crate::block_calls::Tensor {
                        role: crate::block_calls::Role::Buf(role_name),
                        dt: t.dt,
                        shape: &t.shape,
                        stride: &t.stride,
                        offset: t.offset,
                    };
                    let n = crate::buffers::extent(&borrowed).unwrap();
                    if n == 0 {
                        return;
                    }
                    let slot = plan.sizes.entry(r.clone()).or_insert(0);
                    *slot = (*slot).max(n);
                }
                ORole::Weight(w) => {
                    plan.weights.insert(w.clone());
                }
                ORole::Empty => {}
            },
            _ => {}
        }
    }
    for c in cs {
        for x in &c.args {
            note(plan, &x.arg);
        }
    }
}

/// Mirrors `kx_early_test.zig:24` "TF_DSV41_KV_SPLIT_EARLY: the same calls,
/// each index layer's exchange on the side before the q group".
#[test]
fn kx_early_moves_exchange_to_the_side_before_the_q_group() {
    let w = widths();
    let cfg = Config::default();
    let mut backbone = [0u32; 40];
    for (i, l) in backbone.iter_mut().enumerate() {
        *l = i as u32;
    }
    let limit: i64 = 8192;
    let pages = limit / Pool::PAGE;
    for rows in [false, true] {
        for n in [1i64, 6, 16, 24] {
            let o = Options {
                limit,
                r1: true,
                expert_topp: Some(0.85),
                branches: true,
                mhc_defer: true,
                rows,
                pool: Some(Pool {
                    comp_pages: pages / 2 + 2,
                    ik_pages: pages + 1,
                    pts: pages,
                    split: true,
                    ..Pool::default()
                }),
                ..Options::default()
            };
            let mut oe = o;
            oe.pool.as_mut().unwrap().early = true;
            let off = emit(&cfg, &w, o, &backbone, n, 4000, true).unwrap();
            let on = emit(&cfg, &w, oe, &backbone, n, 4000, true).unwrap();
            assert_eq!(off.len(), on.len());
            let mut want: HashMap<String, i32> = HashMap::new();
            for c in &off {
                *want.entry(key(c)).or_insert(0) += 1;
            }
            for c in &on {
                *want.entry(key(c)).or_insert(0) -= 1;
            }
            for v in want.values() {
                assert_eq!(*v, 0);
            }
            let mut moved = 0usize;
            let mut open = false;
            for c in &on {
                if c.join {
                    open = false;
                }
                if c.name == "glue.kx_dense" {
                    assert!(c.side);
                    open = true;
                    moved += 1;
                }
                if c.name == "tf_dsv41_attn_cuda_v1.attn" {
                    assert!(!open);
                }
            }
            let dense = n <= 16 || rows;
            assert_eq!(
                moved,
                if dense {
                    cfg.index_sources.items().len()
                } else {
                    0
                }
            );
            if !dense {
                for (x, y) in off.iter().zip(&on) {
                    assert_eq!(x.name, y.name);
                }
            }
            let read_only = [
                "s.rope.main",
                "s.rope.comp",
                "w.pos",
                "w.pos64",
                "w.out",
                "L.qa",
                "L.qn",
                "w.rows",
            ];
            for role in shared_owned(&on).unwrap() {
                assert!(
                    read_only.contains(&role.as_str()),
                    "kx early: role {role} touched by both streams in a fork region"
                );
            }
        }
    }
}

/// Mirrors `block_test.zig:13` and `:21`: decode emitter rejects zero world
/// before divisions and empty row windows.
#[test]
fn decode_emitter_rejects_zero_world_and_empty_row_windows() {
    let w = widths();
    let cfg = Config::default();
    assert_eq!(
        emit(
            &cfg,
            &w,
            Options {
                world: 0,
                ..Options::default()
            },
            &[0],
            1,
            0,
            false
        )
        .unwrap_err(),
        crate::block_window::WindowError::InvalidBlock
    );
    assert_eq!(
        emit(&cfg, &w, Options::default(), &[0], 0, 0, false).unwrap_err(),
        crate::block_window::WindowError::InvalidBlock
    );
}

/// Mirrors `block_test.zig:29`: whole backbone and DSpark emit named calls
/// and bounded reusable buffer plans.
#[test]
fn whole_backbone_and_dspark_emit_named_calls_and_bounded_reusable_buffer_plans() {
    let w = widths();
    let c = Config::default();
    let mut backbone = [0u32; 40];
    for (i, l) in backbone.iter_mut().enumerate() {
        *l = i as u32;
    }
    let mut plan = crate::buffers::Plan::default();
    for n in [1i64, 2, 8, 16, 17, 32, 64] {
        let cs = emit(
            &c,
            &w,
            Options {
                limit: 8192,
                rope_rows: 10240,
                ..Options::default()
            },
            &backbone,
            n,
            4080,
            true,
        )
        .unwrap();
        assert!(!cs.is_empty());
        add_owned_plan(&mut plan, &cs);
        let mut extensions = 0usize;
        let mut exchanges = 0usize;
        for call in &cs {
            if !call.triton && !call.glue {
                extensions += 1;
            }
            if call.glue && call.name.starts_with("glue.exchange") {
                exchanges += 1;
            }
        }
        assert!(extensions > 0 && exchanges > 0);
    }
    for layer in [40u32, 41, 42] {
        let cs = emit(&c, &w, Options::default(), &[layer], 8, 4000, false).unwrap();
        add_owned_plan(&mut plan, &cs);
    }
    let totals = plan.totals();
    assert!(totals.roles[0] > 0 && totals.roles[1] > 0 && totals.roles[2] > 0);
}

/// Mirrors `block_test.zig:55`: expert scratch admission covers backbone and
/// DSpark windows.
#[test]
fn expert_scratch_admission_covers_backbone_and_dspark_windows() {
    let w = widths();
    let c = Config::default();
    let bad = |o: Options, layers: &[u32]| emit(&c, &w, o, layers, 8, 0, false).unwrap_err();
    assert_eq!(
        bad(
            Options {
                expert_rows: 1,
                expert_topp: None,
                ..Options::default()
            },
            &[0]
        ),
        crate::block_window::WindowError::InvalidBlock
    );
    assert_eq!(
        bad(
            Options {
                dspark_rows: 7,
                ..Options::default()
            },
            &[40]
        ),
        crate::block_window::WindowError::InvalidBlock
    );
    for o in [
        Options {
            expert_rows: -1,
            ..Options::default()
        },
        Options {
            dspark_rows: -1,
            ..Options::default()
        },
        Options {
            branch_rows: -1,
            ..Options::default()
        },
        Options {
            expert_rows: i64::MAX,
            ..Options::default()
        },
        Options {
            dspark_rows: i64::MAX,
            ..Options::default()
        },
    ] {
        assert_eq!(bad(o, &[0]), crate::block_window::WindowError::InvalidBlock);
    }
    for layer in [0u32, 40] {
        let cs = emit(
            &c,
            &w,
            Options {
                expert_rows: 8,
                dspark_rows: 8,
                expert_topp: None,
                ..Options::default()
            },
            &[layer],
            8,
            0,
            false,
        )
        .unwrap();
        let mut plan = crate::buffers::Plan::default();
        add_owned_plan(&mut plan, &cs);
        let mut seen = 0usize;
        for call in &cs {
            if call.name == "tensorfold_exl3_experts_v1.rot_in"
                || call.name == "tensorfold_exl3_experts_v1.group_rot_in"
            {
                let rows = call.args[7].arg.as_i().unwrap();
                let hidden = call.args[8].arg.as_i().unwrap();
                let slots = call.args[9].arg.as_i().unwrap();
                for arg in &call.args[5..7] {
                    let dst = arg.arg.tensor().unwrap();
                    let role = match &dst.role {
                        ORole::Buf(r) => r,
                        _ => panic!("expected buf"),
                    };
                    let need = (rows * hidden * slots * 2) as u64;
                    assert!(plan.sizes[role] >= dst.offset as u64 + need);
                    seen += 1;
                }
            }
        }
        assert!(seen >= 2);
    }
}

/// Mirrors `block_test.zig:85`: default expert routing is exact and pruning
/// is explicit.
#[test]
fn default_expert_routing_is_exact_and_pruning_is_explicit() {
    let w = widths();
    let c = Config::default();
    let exact = emit(&c, &w, Options::default(), &[0], 8, 0, false).unwrap();
    for call in &exact {
        assert_ne!(call.name, "_prune");
    }
    let approx = emit(
        &c,
        &w,
        Options {
            expert_topp: Some(0.85),
            ..Options::default()
        },
        &[0],
        8,
        0,
        false,
    )
    .unwrap();
    assert!(approx.iter().any(|call| call.name == "_prune"));
}

/// Mirrors `block_test.zig:101`: branch row threshold falls back to the main
/// stream above its limit.
#[test]
fn branch_row_threshold_falls_back_to_the_main_stream_above_its_limit() {
    let w = widths();
    let cfg = Config::default();
    let program = emit(
        &cfg,
        &w,
        Options {
            branches: true,
            branch_rows: 1,
            ..Options::default()
        },
        &[0],
        8,
        0,
        false,
    )
    .unwrap();
    for call in &program {
        assert!(!call.side && !call.fork && !call.join);
    }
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

fn float_widths() -> Widths {
    let mut w = widths();
    for proj in crate::float_linear::PROJECTIONS {
        w.dense.insert(format!("L2.attn.{proj}"), 0);
    }
    w
}

/// Mirrors `block_test.zig:149`: a float projection runs on `_plain` into its
/// own columns (decode window mirrored; upstream's prefill segment call
/// remains a documented gap in `block_prefill`).
#[test]
fn a_float_projection_runs_on_plain_into_its_own_columns_in_a_decode_window() {
    let w = float_widths();
    let c = Config::default();
    let hd = i64::from(c.head_dim);
    let window_calls = emit(&c, &w, Options::default(), &[2], 8, 0, false).unwrap();
    let window = plain_launches(&window_calls);
    assert_eq!(window.len(), 5);
    let gate = &window["L2.attn.comp_wgate.plain"];
    assert_eq!(gate.args[6].arg.as_i().unwrap(), 2 * hd);
    assert_eq!(gate.args[4].arg.tensor().unwrap().offset, 2 * hd);
    assert_eq!(gate.grid[1], hd);
    assert_eq!(
        window["L2.attn.comp_wkv.plain"].args[4]
            .arg
            .tensor()
            .unwrap()
            .offset,
        0
    );
    assert_eq!(
        window["L2.attn.wq_a.plain"].args[5].arg.as_i().unwrap(),
        i64::from(c.hidden)
    );
    for call in &window_calls {
        for named in &call.args {
            expect_no_exl3(&named.arg);
        }
    }
    let kept = plain_launches(&emit(&c, &widths(), Options::default(), &[2], 8, 0, false).unwrap());
    assert!(kept.is_empty());
}

/// Mirrors `block_test.zig:179`: a float projection's L2 prefetch source is
/// its fp32 matrix whole, never its EXL3 parts.
#[test]
fn a_float_projections_l2_prefetch_source_is_its_fp32_matrix_whole() {
    let w = float_widths();
    let c = Config::default();
    let e = crate::block_window::Emitter::new(&c, &w, Options::default(), 1, 0);
    let srcs = e.l2pf_sources(2, crate::block_window::L2Site::X).unwrap();
    let want = [
        (
            "L2.attn.wq_a",
            4 * i64::from(c.hidden) * i64::from(c.q_lora),
        ),
        (
            "L2.attn.comp_wkv",
            4 * i64::from(c.hidden) * i64::from(c.head_dim),
        ),
        (
            "L2.attn.comp_wgate",
            4 * i64::from(c.hidden) * i64::from(c.head_dim),
        ),
        (
            "L2.attn.ix_wq_b",
            4 * i64::from(c.q_lora) * i64::from(c.index_heads) * i64::from(c.index_dim),
        ),
    ];
    for (stem, bytes) in want {
        let mut found = false;
        for s in &srcs {
            if s.name.starts_with(stem) {
                assert_eq!(s.kind, crate::block_window::SourceKind::Weight);
                assert!(s.name.ends_with(".plain") && !found);
                assert_eq!(s.bytes, bytes as u64);
                found = true;
            }
        }
        assert!(found, "missing prefetch source {stem}");
    }
}

/// Mirrors `block_test.zig:206`: with `r1` a float ix_wq_b reads the q rows
/// its own `_rms` launch normed.
#[test]
fn with_r1_a_float_ix_wq_b_reads_the_q_rows_its_own_rms_launch_normed() {
    let w = float_widths();
    let c = Config::default();
    let calls = emit(
        &c,
        &w,
        Options {
            r1: true,
            ..Options::default()
        },
        &[2],
        8,
        0,
        false,
    )
    .unwrap();
    let mut normed: Option<String> = None;
    let mut plain_x: Option<String> = None;
    for call in &calls {
        if call.name == "_rms" {
            if let Some(ORole::Weight(w)) = call.args[2].arg.tensor().map(|t| &t.role) {
                if w == "L2.attn.q_norm" {
                    assert_eq!(
                        call.args[0].arg.tensor().unwrap().role,
                        ORole::Buf("L.qa".to_owned())
                    );
                    if let ORole::Buf(b) = &call.args[3].arg.tensor().unwrap().role {
                        normed = Some(b.clone());
                    }
                }
            }
        }
        if call.name == "_plain" {
            if let Some(ORole::Weight(w)) = call.args[2].arg.tensor().map(|t| &t.role) {
                if w == "L2.attn.ix_wq_b.plain" {
                    assert!(normed.is_some());
                    if let ORole::Buf(b) = &call.args[0].arg.tensor().unwrap().role {
                        plain_x = Some(b.clone());
                    }
                }
            }
        }
    }
    assert_eq!(normed.unwrap(), plain_x.unwrap());
}

fn hold_call(name: &str, glue: bool, ds: bool, dj: bool) -> OCall {
    OCall {
        triton: false,
        glue,
        begin: crate::block_calls::Begin::None,
        name: name.to_owned(),
        grid: [1, 1, 1],
        args: Vec::new(),
        side: false,
        fork: false,
        join: false,
        mark: 0,
        wait: 0,
        defer_side: ds,
        defer_join: dj,
    }
}

/// Mirrors `mhc_pfdec_test.zig:431`: `calls.holdDeferred` keeps a launch with
/// no exchange or join after it or carrying other marks, never past another
/// deferred launch, and moves one before its join.
#[test]
fn hold_deferred_moves_only_eligible_deferred_launches() {
    let mut cs = vec![
        hold_call("coef", false, true, false),
        hold_call("a", false, false, false),
        hold_call("b", false, false, false),
        hold_call("glue.exchange", true, false, false),
        hold_call("site", false, false, true),
        hold_call("coef2", false, true, false),
        hold_call("c", false, false, false),
    ];
    crate::block_window::hold_deferred_owned(&mut cs);
    let names: Vec<&str> = cs.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["a", "b", "coef", "glue.exchange", "site", "coef2", "c"]
    );
    let mut js = vec![
        hold_call("coef", false, true, false),
        hold_call("a", false, false, false),
        hold_call("site", false, false, true),
        hold_call("glue.exchange", true, false, false),
    ];
    crate::block_window::hold_deferred_owned(&mut js);
    let names: Vec<&str> = js.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, vec!["a", "coef", "site", "glue.exchange"]);
    let mut fs = vec![
        hold_call("coef", false, true, false),
        hold_call("a", false, false, false),
        hold_call("glue.exchange", true, false, false),
    ];
    fs[0].fork = true;
    crate::block_window::hold_deferred_owned(&mut fs);
    assert_eq!(fs[0].name, "coef");
}
