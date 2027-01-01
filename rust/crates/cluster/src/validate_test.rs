//! `tensorfold config validate FILE` on the host: valid, invalid, missing,
//! and usage, with no probes or planning.
//!
//! Mirrors the 7 walks of `zig/src/cluster/validate_test.zig` (125 lines).

use super::validate::{self, Env, Run, USAGE};
use std::sync::atomic::{AtomicU64, Ordering};

/// The worked example from `zig/src/cluster/config_test.zig:10 example`
/// (the same JSON the Rust config tests pin in `config::tests::EXAMPLE`).
const EXAMPLE: &str = r#"{
  "schema": "tensorfold-cluster/1",
  "cluster": "four-studios",
  "transport": "mcdma",
  "ssh": { "user": "tf", "key": "~/.ssh/cluster" },
  "nodes": [
    { "name": "node-a", "address": "192.0.2.10", "backend": "metal", "chip": "Apple M3 Ultra", "memory_gb": 512, "ports": "auto",
      "library": "/opt/mcdma/libmcdma-fabric.dylib" },
    { "name": "node-b", "address": "node-b.local", "via": "node-a", "backend": "metal", "ports": "auto" },
    { "name": "node-c", "address": "node-c.local", "via": "node-a", "backend": "metal",
      "ports": [ { "device": "rdma_en3", "peer": "node-b", "gbps": 80 }, { "device": "rdma_en4", "peer": "node-a", "gbps": 80 } ] },
    { "name": "node-d", "address": "node-d.local", "via": "node-a", "backend": "metal" },
    { "name": "node-e", "address": "192.0.2.21", "backend": "cuda", "gpu": "GB10", "memory_gb": 128, "library": "/opt/mcdma/libmcdma-fabric.so" },
    { "name": "spark2", "address": "192.0.2.22", "backend": "cuda", "gpu": "GB10", "memory_gb": 128 }
  ],
  "links": [
    { "name": "a-e", "kind": "cx5", "mtu": 1024,
      "ends": [ { "node": "node-a", "device": "rdma_mcrdma0", "via": "en7/192.0.2.31", "port": 7490, "gid": 0 },
                { "node": "node-e", "device": "rocep1s0f1", "via": "enp1s0f1np1/192.0.2.30", "port": 7491, "gid": 1 } ] }
  ],
  "models": {
    "kimi-k3": {
      "path": "/models/moonshotai/Kimi-K3",
      "nodes": ["node-a", "node-b", "node-c", "node-d"],
      "parallel": { "tensor": 4, "pipeline": 1, "expert": 4 },
      "mode": "converged",
      "drafter": { "path": "/models/kimi-k3-dflash", "size_gb": 4, "uses_target_head": true },
      "context": 262144, "streams": 2
    },
    "glm-5.3": {
      "path": { "node-a": "/models/glm53", "node-b": "/models/glm53", "node-c": "/data/glm53", "node-d": "/models/glm53" },
      "nodes": ["node-a", "node-b", "node-c", "node-d"],
      "parallel": { "tensor": "auto", "pipeline": "auto", "expert": "auto" }
    },
    "qwen-27b": {
      "path": "/models/qwen27b",
      "nodes": ["node-e", "node-a"],
      "mode": "disaggregated", "prefill": ["node-e"], "decode": ["node-a"]
    }
  }
}"#;

fn run(args: &[&str]) -> Run {
    let mut out = String::new();
    let mut err = String::new();
    let code = validate::run(
        Env {
            out: &mut out,
            err: &mut err,
        },
        args,
    );
    Run { out, err, code }
}

fn has(text: &str, needle: &str) -> bool {
    if text.contains(needle) {
        return true;
    }
    eprintln!("missing {needle:?} in:\n{text}");
    false
}

static NEXT: AtomicU64 = AtomicU64::new(0);

/// Writes `data` to a unique temp `cluster.json`, returning its path and a
/// guard that removes it on drop.
fn write_cluster(data: &str) -> (String, TempFile) {
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("tf-config-validate-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cluster.json");
    std::fs::write(&path, data).unwrap();
    let shown = path.to_string_lossy().into_owned();
    (shown, TempFile { dir })
}

struct TempFile {
    dir: std::path::PathBuf,
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn only_the_config_command_belongs_to_this_entry() {
    // upstream validate_test.zig:36
    assert!(validate::wants(&["config"]));
    assert!(validate::wants(&["config", "validate", "c.json"]));
    assert!(!validate::wants(&["cluster", "check"]));
    assert!(!validate::wants(&["serve"]));
    assert!(!validate::wants(&[]));
}

#[test]
fn the_worked_example_exits_0_and_names_the_path_and_counts() {
    // upstream validate_test.zig:42
    let (file, _guard) = write_cluster(EXAMPLE);
    let got = run(&["config", "validate", &file]);
    assert_eq!(got.code, 0);
    assert!(has(&got.out, &file));
    assert!(has(&got.out, "6 nodes"));
    assert!(has(&got.out, "3 models"));
    assert_eq!(got.err, "");
}

#[test]
fn an_unknown_backend_exits_1_and_names_it() {
    // upstream validate_test.zig:59
    let (file, _guard) = write_cluster(
        r#"{"schema":"tensorfold-cluster/1","cluster":"x","nodes":[{"name":"a","address":"h","backend":"rocm"}]}"#,
    );
    let got = run(&["config", "validate", &file]);
    assert_eq!(got.code, 1);
    assert!(has(&got.err, "backend"));
    assert_eq!(got.out, "");
}

#[test]
fn a_wrong_type_exits_1_and_names_the_field() {
    // upstream validate_test.zig:70
    let (file, _guard) =
        write_cluster(r#"{"schema":"tensorfold-cluster/1","cluster":"x","nodes":"nope"}"#);
    let got = run(&["config", "validate", &file]);
    assert_eq!(got.code, 1);
    assert!(has(&got.err, "nodes: must be an array"));
    assert_eq!(got.out, "");
}

#[test]
fn a_conflicting_layout_exits_1_and_names_the_problem() {
    // upstream validate_test.zig:81
    let (file, _guard) = write_cluster(
        "{\"schema\":\"tensorfold-cluster/1\",\"cluster\":\"x\",\n\
         \"nodes\":[{\"name\":\"m1\",\"address\":\"h\",\"backend\":\"metal\"},{\"name\":\"m2\",\"address\":\"h\",\"backend\":\"metal\"},\n\
         {\"name\":\"c1\",\"address\":\"h\",\"backend\":\"cuda\"},{\"name\":\"c2\",\"address\":\"h\",\"backend\":\"cuda\"}],\n\
         \"models\":{\"k\":{\"path\":\"/m\",\"nodes\":[\"m1\",\"m2\",\"c1\",\"c2\"],\"parallel\":{\"tensor\":3}}}}",
    );
    let got = run(&["config", "validate", &file]);
    assert_eq!(got.code, 1);
    assert!(has(&got.err, "does not divide"));
    assert_eq!(got.out, "");
}

#[test]
fn a_missing_path_exits_1_and_includes_the_path_tried() {
    // upstream validate_test.zig:98
    let path = "no-such-cluster-9f3a.json";
    let got = run(&["config", "validate", path]);
    assert_eq!(got.code, 1);
    assert!(has(&got.err, path));
    assert!(has(&got.err, "FileNotFound"));
    assert_eq!(got.out, "");
}

#[test]
fn bad_usage_exits_2() {
    // upstream validate_test.zig:107
    let cases: [&[&str]; 6] = [
        &["config"],
        &["config", "validate"],
        &["config", "check", "c.json"],
        &["config", "validate", "a.json", "b.json"],
        &["config", "validate", "--cluster", "c.json"],
        &["config", "validate", "--help"],
    ];
    for args in cases {
        let got = run(args);
        if got.code != 2 {
            eprintln!("usage: exit {}\n{}{}", got.code, got.out, got.err);
        }
        assert_eq!(got.code, 2);
        assert!(has(&got.err, USAGE.trim_end()));
        assert_eq!(got.out, "");
    }
}
