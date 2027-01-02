//! Host walks over DSpark `emitChain` and the capture-dir phase grouping:
//! mirrors `slot_drafts_chain_test.zig:134` and pins
//! `dspark_emit.zig:447`-`:487` `phases`/`phaseCalls`.

use crate::block::{Options, Widths};
use crate::block_calls::Dt;
use crate::block_window::{OArg, ORole};
use crate::calls_check_owned::owned_launches;
use crate::config::Config;
use crate::dspark_emit_window::{
    CHAIN_KP, chain_roles, emit_chain, emit_ingest, emit_pass, emit_pass_slots,
};
use crate::dspark_phases::{phase_calls, phases_text, slots_of};
use crate::widths_listing::{parse_dense, parse_experts};
use serde_json::Value;

fn widths() -> Widths {
    let mut w = Widths::default();
    parse_dense(&mut w, include_str!("../fixtures/dense-k2.txt")).unwrap();
    parse_experts(&mut w, include_str!("../fixtures/expert-k2.txt")).unwrap();
    w
}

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

/// Mirrors `slot_drafts_chain_test.zig:134`: `emitChain` is the captured
/// `_chain` launch (names, dtypes, shapes, weights, constexprs); without the
/// confidence head HID/CW/CONF alias cval and D is 1024.
#[test]
fn device_chain_emit_chain_is_the_captured_chain_launch() {
    let cfg = Config::default();
    let w = widths();
    let o = Options {
        taps: true,
        ..Options::default()
    };
    let cap: Value = serde_json::from_str(include_str!("../fixtures/chain-op-cap16.json")).unwrap();
    let want = cap.get("args").and_then(Value::as_array).unwrap();
    let cs = emit_chain(&cfg, &w, o, i64::from(cfg.dspark_block), 1, 128, true).unwrap();
    assert_eq!(cs.len(), 1);
    let c = &cs[0];
    assert_eq!(c.name, "_chain");
    assert!(c.triton);
    let g = cap.get("grid").and_then(Value::as_array).unwrap();
    for (x, y) in c.grid.iter().zip(g) {
        assert_eq!(y.as_i64().unwrap(), *x);
    }
    assert_eq!(want.len(), c.args.len());
    for (x, w) in c.args.iter().zip(want) {
        let wo = w.as_object().unwrap();
        assert_eq!(wo.get("name").and_then(Value::as_str).unwrap(), x.name);
        let kind = wo.get("t").and_then(Value::as_str).unwrap();
        if kind == "tensor" {
            let OArg::T(t) = &x.arg else {
                panic!("{}: not a tensor", x.name);
            };
            let dt = wo.get("dtype").and_then(Value::as_str).unwrap();
            let ours = match t.dt {
                Dt::I32 => "int32",
                Dt::I64 => "int64",
                Dt::F32 => "float32",
                Dt::F64 => "float64",
                Dt::Bf16 => "bfloat16",
                _ => "?",
            };
            assert_eq!(dt, ours, "{}", x.name);
            let shape = wo.get("shape").and_then(Value::as_array).unwrap();
            assert_eq!(shape.len(), t.shape.len(), "{}", x.name);
            for (p, q) in shape.iter().zip(&t.shape) {
                assert_eq!(p.as_i64().unwrap(), *q, "{}", x.name);
            }
            let stride = wo.get("stride").and_then(Value::as_array).unwrap();
            assert_eq!(stride.len(), t.stride.len(), "{}", x.name);
            for (p, q) in stride.iter().zip(&t.stride) {
                assert_eq!(p.as_i64().unwrap(), *q, "{}", x.name);
            }
            if let Some(wn) = wo.get("weight").and_then(Value::as_str) {
                assert_eq!(&ORole::Weight(wn.to_owned()), &t.role, "{}", x.name);
            } else {
                assert!(matches!(t.role, ORole::Buf(_)), "{}", x.name);
            }
        } else if kind == "int" {
            let v = wo.get("v").and_then(Value::as_i64).unwrap();
            assert!(matches!(x.arg, OArg::I(got) if got == v), "{}", x.name);
        } else if kind == "bool" {
            let v = wo.get("v").and_then(Value::as_bool).unwrap();
            assert!(matches!(x.arg, OArg::B(got) if got == v), "{}", x.name);
        } else {
            panic!("{}: unexpected arg kind {kind}", x.name);
        }
    }
    // without the confidence head HID / CW / CONF are cval's tensor, D 1024
    let nc = &emit_chain(&cfg, &w, o, i64::from(cfg.dspark_block), 3, 128, false).unwrap()[0];
    for x in &nc.args {
        if x.name == "HID" || x.name == "CW" || x.name == "CONF" {
            let OArg::T(t) = &x.arg else {
                panic!("{}: not a tensor", x.name);
            };
            assert_eq!(
                t.role,
                ORole::Buf(chain_roles::CVAL.to_owned()),
                "{}",
                x.name
            );
        }
    }
    assert_eq!(nc.grid[0], 3);
    let d = nc
        .args
        .iter()
        .find(|x| x.name == "D")
        .and_then(|x| match x.arg {
            OArg::I(v) => Some(v),
            _ => None,
        });
    assert_eq!(d, Some(1024));
}

/// Port-added: `emitChain` refuses candidates past `chain_kp`
/// (`dspark_emit.zig:400`); `slotsOf` parses slot counts and refuses junk.
#[test]
fn port_added_emit_chain_refuses_candidate_width_and_slots_of_parses() {
    let cfg = Config::default();
    let w = widths();
    let o = Options {
        taps: true,
        ..Options::default()
    };
    assert_eq!(
        emit_chain(
            &cfg,
            &w,
            o,
            i64::from(cfg.dspark_block),
            1,
            CHAIN_KP + 1,
            true
        ),
        Err(crate::block_window::WindowError::CandidateWidth)
    );
    assert!(emit_chain(&cfg, &w, o, i64::from(cfg.dspark_block), 1, CHAIN_KP, true).is_ok());
    assert_eq!(slots_of("q4"), Ok(4));
    assert_eq!(slots_of("q0"), Ok(0));
    assert!(slots_of("q").is_err());
    assert!(slots_of("qx").is_err());
}

/// Port-added: `phases` groups a capture's set-P ops by drafter phase in
/// first-seen order, skips `_keys`/`_chain` and non-P sets, and derives rows
/// and taps row skip (`dspark_emit.zig:447`-`:472`); `phaseCalls` filters
/// glue out of each phase's emitter output (`dspark_emit.zig:475`-`:487`).
#[test]
fn port_added_phases_and_phase_calls_group_skip_and_emit() {
    let cfg = Config::default();
    let mut w = widths_pins();
    let k2 = w.k2("L40.attn.wkv").unwrap();
    w.dense.insert("dspark.main_proj".to_owned(), k2);
    let meta = r#"{"prompt": 300}"#;
    let ops = [
        r#"{"set": "P", "phase": "i0", "name": "a"}"#,
        r#"{"set": "P", "phase": "i0", "name": "_keys"}"#,
        r#"{"set": "P", "phase": "i1", "name": "b"}"#,
        r#"{"set": "P", "phase": "q2", "name": "_chain"}"#,
        r#"{"set": "P", "phase": "q2", "name": "c"}"#,
        r#"{"set": "P", "phase": "d0", "name": "d"}"#,
        r#"{"set": "D", "phase": "i0", "name": "skip-set"}"#,
        r#"{"set": "P", "phase": "i0", "name": "e"}"#,
    ]
    .join("\n");
    let ps = phases_text(meta, &ops, &cfg).unwrap();
    assert_eq!(
        ps.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
        vec!["i0", "i1", "q2", "d0"]
    );
    assert_eq!(
        (ps[0].n, ps[0].skip, ps[0].ops.len()),
        (i64::from(cfg.window), 300 - i64::from(cfg.window), 2)
    );
    assert_eq!(
        ps[0]
            .ops
            .iter()
            .map(|o| o.get("name").and_then(Value::as_str).unwrap())
            .collect::<Vec<_>>(),
        vec!["a", "e"]
    );
    assert_eq!((ps[1].n, ps[1].skip), (1, 0));
    assert_eq!((ps[2].n, ps[2].skip), (2 * i64::from(cfg.dspark_block), 0));
    assert_eq!(ps[3].n, i64::from(cfg.dspark_block));

    let o = Options::default();
    let i0 = phase_calls(&cfg, &w, o, &ps[0]).unwrap();
    let direct_i0 = owned_launches(&emit_ingest(&cfg, &w, o, ps[0].n, ps[0].skip).unwrap());
    assert_eq!(i0.len(), direct_i0.len());
    assert_eq!(
        i0.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
        direct_i0
            .iter()
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>()
    );
    let q2 = phase_calls(&cfg, &w, o, &ps[2]).unwrap();
    let direct_q2 =
        owned_launches(&emit_pass_slots(&cfg, &w, o, i64::from(cfg.dspark_block), 2, 2).unwrap());
    assert_eq!(q2.len(), direct_q2.len());
    assert_eq!(q2[0].name, direct_q2[0].name);
    let d0 = phase_calls(&cfg, &w, o, &ps[3]).unwrap();
    let direct_d0 = owned_launches(&emit_pass(&cfg, &w, o, ps[3].n).unwrap());
    assert_eq!(d0.len(), direct_d0.len());
    assert_eq!(d0[0].name, direct_d0[0].name);
    assert_eq!(
        phases_text("{}", "", &cfg),
        Err(crate::calls_check::Error::BadJson)
    );
}
