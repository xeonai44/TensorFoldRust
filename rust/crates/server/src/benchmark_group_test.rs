//! Loaded-topology receipts, client provenance and unchanged community-v1
//! bytes from `zig/src/server/benchmark_group_test.zig`.
//!
//! Host mirror of the four pure-host walks (`:42`, `:60`, `:90`, `:109`) over
//! the ported `benchmark_check`, `benchmark_receipt`, `benchmark_manifest`
//! and core `benchmark_group` modules. The three CLI/fake-server walks
//! (`:128`, `:161`) and the idle-unload harness walk (`:198`) are not mirrored
//! here.

use crate::benchmark_check::{self as check, Mode};
use crate::benchmark_manifest;
use crate::benchmark_receipt::{self as receipt, test_support};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use tensorfold_core::benchmark_group::{self, Wire};

const NOW_MS: i64 = 1_767_225_600_000 + 60_000;
const V1: &str = include_str!("../fixtures/benchmark_v1.json");

/// Synthetic loaded topology shared by the upstream fixture.
///
/// Upstream: `zig/src/server/benchmark_group_fixture.zig:7  pub fn topology`.
fn topology(world: u32, multi: bool) -> Value {
    let mut all = vec![Wire::default(); world as usize];
    for (i, w) in all.iter_mut().enumerate() {
        w.rank = i as u32;
        w.world = world;
        w.memory = 128 << 30;
        w.gpu_memory = 120 << 30;
        w.device_known = 1;
        w.node[0] = if multi { (i + 1) as u8 } else { 1 };
        w.device[0] = (i + 1) as u8;
        w.cpu[..11].copy_from_slice(b"Example CPU");
        w.gpu[..11].copy_from_slice(b"Example GPU");
    }
    let bytes = benchmark_group::assemble(&all).expect("assembled topology");
    crate::json_parse::parse(bytes.as_bytes()).expect("topology JSON")
}

/// Upstream: `zig/src/server/benchmark_group_test.zig:16  pub fn document`.
fn document(world: u32, backend: &str) -> Value {
    let g = topology(world, true);
    let mut rt = Map::new();
    rt.insert("tensorfold_version".into(), Value::from("9.8.7"));
    rt.insert("backend".into(), Value::from(backend));
    rt.insert("python_version".into(), Value::from("none"));
    rt.insert(
        "platform".into(),
        Value::from(if backend == "mlx" { "macos" } else { "linux" }),
    );
    let mut model = Map::new();
    model.insert(
        "revision".into(),
        Value::from("0123456789abcdef0123456789abcdef01234567"),
    );
    let mut o = Map::new();
    o.insert("schema_version".into(), Value::from(1u8));
    o.insert("rank_count".into(), Value::from(world));
    o.insert("group".into(), g.clone());
    o.insert("runtime".into(), Value::Object(rt));
    o.insert("model".into(), Value::Object(model));
    o.insert(
        "hardware".into(),
        g.get("nodes")
            .and_then(Value::as_array)
            .and_then(|n| n.first())
            .and_then(|n| n.get("hardware"))
            .cloned()
            .expect("node hardware"),
    );
    Value::Object(o)
}

/// Upstream: `zig/src/server/benchmark_group_test.zig:35  fn grouped`.
fn grouped(n: u32, multi: bool) -> Value {
    let mut v = test_support::valid();
    if let Some(o) = v.as_object_mut() {
        o.insert("group".into(), topology(n, multi));
        if let Some(settings) = o.get_mut("settings").and_then(Value::as_object_mut) {
            settings.insert("rank_count".into(), Value::from(n));
        }
    }
    v
}

fn check_receipt(v: &Value, mode: Mode) -> String {
    let mut why = String::new();
    assert!(
        check::receipt(v, mode, NOW_MS, &mut why),
        "receipt refused: {why}"
    );
    why
}

fn refuse_receipt(v: &Value, mode: Mode) -> String {
    let mut why = String::new();
    assert!(!check::receipt(v, mode, NOW_MS, &mut why));
    why
}

/// Upstream: `zig/src/server/benchmark_group_test.zig:42  test "benchmark
/// group: v2 accepts 1/2/4/8 ranks in separate single-node and multi-node
/// categories"`.
#[test]
fn benchmark_group_v2_accepts_1_2_4_8_ranks_in_separate_single_node_and_multi_node_categories() {
    for n in [1u32, 2, 4, 8] {
        for multi in [false, true] {
            let v = grouped(n, multi);
            check_receipt(&v, Mode::Save);
            check_receipt(&v, Mode::Publish);
            let g = v.get("group").expect("group");
            let want = if multi && n > 1 {
                "multi-node"
            } else {
                "single-node"
            };
            assert_eq!(g.get("category").and_then(Value::as_str), Some(want));
            let doc = document(n, "cuda");
            let body = serde_json::to_string(&doc).expect("document JSON");
            let facts = benchmark_manifest::parse(body.as_bytes(), "cuda").expect("manifest");
            assert_eq!(facts.rank_count, Some(n as u8));
            assert!(facts.group.is_some());
        }
    }
}

/// Upstream: `zig/src/server/benchmark_group_test.zig:60  test "benchmark
/// group: forged counts, sources, rank cover and node hardware fail closed"`.
#[test]
fn benchmark_group_forged_counts_sources_rank_cover_and_node_hardware_fail_closed() {
    let faults: [(&[&str], Option<&str>); 12] = [
        (&["settings", "rank_count"], Some("8")),
        (&["group", "rank_count"], Some("2")),
        (&["group", "source"], Some("\"environment\"")),
        (&["group", "category"], Some("\"single-node\"")),
        (&["group", "nodes", "1", "id"], Some("0")),
        (&["group", "nodes", "1", "ranks"], Some("[0]")),
        (&["group", "nodes", "1", "ranks"], Some("[]")),
        (&["group", "nodes", "1", "ranks"], Some("[4]")),
        (
            &["group", "nodes", "1", "hardware", "source"],
            Some("\"unavailable\""),
        ),
        (&["group", "nodes", "1", "hardware", "gpu_count"], Some("2")),
        (&["group", "hostname"], Some("\"private\"")),
        (&["group"], None),
    ];
    for (path, text) in faults {
        let mut v = grouped(4, true);
        test_support::set(&mut v, path, text);
        let why = refuse_receipt(&v, Mode::Save);
        assert!(!why.is_empty());
    }
    let mut doc = document(4, "cuda");
    if let Some(o) = doc.as_object_mut() {
        o.insert("rank_count".into(), Value::from(8u8));
    }
    let body = serde_json::to_string(&doc).expect("document JSON");
    assert!(benchmark_manifest::parse(body.as_bytes(), "cuda").is_none());
}

/// Upstream: `zig/src/server/benchmark_group_test.zig:90  test "benchmark
/// group: community-v1 keeps its frozen canonical bytes and original rank
/// bound"`.
#[test]
fn benchmark_group_community_v1_keeps_its_frozen_canonical_bytes_and_original_rank_bound() {
    let mut v: Value = crate::json_parse::parse(V1.as_bytes()).expect("parse v1");
    check_receipt(&v, Mode::Publish);
    let mut canonical = receipt::canonical(&v);
    canonical.push(b'\n');
    assert_eq!(String::from_utf8(canonical).expect("utf8"), V1);
    test_support::set(&mut v, &["settings", "rank_count"], Some("4"));
    let why = refuse_receipt(&v, Mode::Save);
    assert_eq!(why, "settings.rank_count must be 1, 2 or null");
    test_support::set(&mut v, &["settings", "rank_count"], Some("2"));
    check_receipt(&v, Mode::Save);
    if let Some(o) = v.as_object_mut() {
        o.insert("group".into(), topology(2, false));
    }
    let why = refuse_receipt(&v, Mode::Save);
    assert_eq!(
        why,
        "receipt must hold exactly the community receipt fields"
    );
}

/// Upstream: `zig/src/server/benchmark_group_test.zig:109  test "benchmark
/// group: environment counts cannot replace loaded or unavailable group
/// facts"`.
#[test]
fn benchmark_group_environment_counts_cannot_replace_loaded_or_unavailable_group_facts() {
    let mut env = BTreeMap::new();
    env.insert("TF_NEMOTRON_WORLD".to_string(), "8".to_string());
    env.insert("TF_BENCHMARK_RANK_COUNT".to_string(), "2".to_string());
    let bytes = serde_json::to_string(&topology(4, true)).expect("topology JSON");
    let loaded = tensorfold_core::benchmark_info::Snapshot {
        ranks: Some(4),
        group: Some(bytes),
    };
    let d = benchmark_manifest::serve_document(&env, "9.8.7", "cuda", "", &loaded);
    assert_eq!(
        d.get("rank_count").and_then(Value::as_i64),
        Some(4),
        "loaded rank count survives environment hints"
    );
    let body = serde_json::to_string(&d).expect("document JSON");
    let facts = benchmark_manifest::parse(body.as_bytes(), "cuda").expect("manifest");
    assert_eq!(facts.rank_count, Some(4));
    assert!(facts.group.is_some());
    for n in [None, Some(4u32)] {
        let missing = tensorfold_core::benchmark_info::Snapshot {
            ranks: n,
            group: None,
        };
        let d = benchmark_manifest::serve_document(&env, "9.8.7", "cuda", "", &missing);
        let body = serde_json::to_string(&d).expect("document JSON");
        let facts = benchmark_manifest::parse(body.as_bytes(), "cuda").expect("manifest");
        assert_eq!(facts.rank_count, None);
        assert!(facts.group.is_none());
    }
}
