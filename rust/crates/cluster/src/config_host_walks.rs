//! Host walks for cluster.json links, MCDMA node fields, per-node paths,
//! `bin`, and the init writer round trip.
//!
//! Mirrors the seven remaining walks of `zig/src/cluster/config_test.zig`
//! (`:112`, `:135`, `:159`, `:181`, `:189`, `:211`, `:219`); the worked
//! example, broken file and explicit layout walks are inline in `config.rs`.

use crate::config::{Config, ConfigError, Problems, parse};
use crate::launch;
use tensorfold_fabric::rdma::LinkKind;

const TOP: &str = "{\"schema\":\"tensorfold-cluster/1\",\"cluster\":\"x\",";
const MACS: &str = "\"nodes\":[{\"name\":\"m1\",\"address\":\"h\",\"backend\":\"metal\"},{\"name\":\"m2\",\"address\":\"h\",\"backend\":\"metal\"},{\"name\":\"c1\",\"address\":\"h\",\"backend\":\"cuda\"},{\"name\":\"c2\",\"address\":\"h\",\"backend\":\"cuda\"}],";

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

fn check(text: &str, want: &[&str]) {
    let mut probs = Problems::default();
    let _ = parse(text, &mut probs);
    for w in want {
        assert!(
            probs.list.iter().any(|p| p.contains(w)),
            "missing problem {:?}; got:\n{}",
            w,
            probs.list.join("\n")
        );
    }
    if want.is_empty() {
        assert!(probs.ok(), "{}", probs.list.join("\n"));
    }
}

fn json(rest: &str) -> String {
    format!("{TOP}{MACS}{rest}")
}

fn top(rest: &str) -> String {
    format!("{TOP}{rest}")
}

fn link_file(fields: &str, a_end: &str, b_end: &str) -> String {
    let mut s = String::from(TOP);
    s.push_str(MACS);
    s.push_str("\"links\":[{\"name\":\"l1\"");
    s.push_str(fields);
    s.push_str(",\"ends\":[{\"node\":\"m1\",\"device\":\"rdma_mcrdma0\",\"via\":\"en7/192.0.2.2\",\"port\":7490");
    s.push_str(a_end);
    s.push_str(
        "},{\"node\":\"c1\",\"device\":\"rocep1s0f1\",\"via\":\"enp1/192.0.2.1\",\"port\":7490",
    );
    s.push_str(b_end);
    s.push_str("}]}]}");
    s
}

/// `config_test.zig:112`: a node's MCDMA library and a link declared once.
#[test]
fn a_nodes_mcdma_library_and_a_link_declared_once_are_read_from_both_ends() {
    let mut probs = Problems::default();
    let c = parse(EXAMPLE, &mut probs).expect("the example parses");
    assert_eq!(
        c.nodes[0].library.as_deref(),
        Some("/opt/mcdma/libmcdma-fabric.dylib")
    );
    assert_eq!(
        c.nodes[4].library.as_deref(),
        Some("/opt/mcdma/libmcdma-fabric.so")
    );
    assert_eq!(None, c.nodes[1].library.as_deref());
    assert_eq!(1, c.links.len());
    let l = c.link_between("node-e", "node-a").expect("the link");
    assert_eq!("a-e", l.name);
    assert_eq!(Some(LinkKind::Cx5), l.kind);
    assert_eq!(1024, l.mtu);
    assert_eq!(Some(1), l.end_of("node-e"));
    assert_eq!("rdma_mcrdma0", l.ends[0].device);
    assert_eq!("en7/192.0.2.31", l.ends[0].via);
    assert_eq!(7490, l.ends[0].port);
    assert_eq!(7491, l.ends[1].port);
    assert_eq!(0, l.ends[0].gid_index());
    assert_eq!(1, l.ends[1].gid_index());
    assert!(c.link_between("node-a", "node-b").is_none());
}

/// `config_test.zig:135`: a link's defaults are MCDMA's.
#[test]
fn a_links_defaults_are_mcdmas_mtu_4096_kind_unset_gid_1_or_scan_a_bond() {
    let mut probs = Problems::default();
    let c = parse(
        &json(
            r#""links":[{"name":"tb","ends":[{"node":"m1","device":"rdma_en3+rdma_en4+rdma_en5","via":"en3/192.0.2.2","port":7400},{"node":"m2","device":"rdma_en3","via":"en3/192.0.2.1","port":7400}]}]}"#,
        ),
        &mut probs,
    )
    .expect("the link parses");
    let l = &c.links[0];
    assert_eq!(4096, l.mtu);
    assert_eq!(None, l.kind);
    assert_eq!(None, l.ends[0].gid);
    assert_eq!(-1, l.ends[0].gid_index());
    assert_eq!(1, l.ends[1].gid_index());
}

/// `config_test.zig:159`: every broken link or library names what to change,
/// before anything opens.
#[test]
fn every_broken_link_or_library_names_what_to_change_before_anything_opens() {
    check(
        &link_file(",\"kind\":\"cx5\",\"mtu\":1024", ",\"gid\":0", ",\"gid\":1"),
        &[],
    );
    check(
        &link_file(",\"kind\":\"cx7\"", "", ""),
        &["kind: \"tb5\" or \"cx5\""],
    );
    check(
        &link_file(",\"kind\":2", "", ""),
        &["kind: \"tb5\" or \"cx5\""],
    );
    check(
        &link_file(",\"mtu\":1500", "", ""),
        &["mtu: 1024, 2048 or 4096"],
    );
    check(
        &link_file(",\"mtu\":\"1024\"", "", ""),
        &["mtu: 1024, 2048 or 4096"],
    );
    check(
        &link_file(",\"kind\":\"cx5\"", "", ",\"gid\":1"),
        &["needs its RoCE v2 GID index"],
    );
    check(
        &link_file(",\"kind\":\"cx5\"", ",\"gid\":-1", ",\"gid\":1"),
        &["needs its RoCE v2 GID index"],
    );
    check(
        &link_file(",\"kind\":\"cx5\"", ",\"gid\":1", ",\"gid\":1"),
        &["GID index 0 only"],
    );
    check(
        &link_file("", ",\"gid\":-2", ""),
        &["gid: a GID index from 0 to 255"],
    );
    check(
        &link_file(",\"kind\":\"tb5\"", "", ""),
        &["c1 is a CUDA host"],
    );
    check(
        &json(
            r#""links":[{"name":"l1","ends":[{"node":"m1","device":"d","via":"v","port":70000},{"node":"m2","device":"d","via":"v","port":"1"}]}]}"#,
        ),
        &[
            "ends[0].port: an exchange port from 1 to 65535",
            "ends[1].port: an exchange port",
        ],
    );
    check(
        &json(
            r#""links":[{"name":"bad name!","ends":[{"node":"m1","device":"","via":"en7 /x","port":7490},{"node":"m1","device":"d","via":"v"}]}]}"#,
        ),
        &[
            "links[0].name: 1-20 characters",
            "device: an RDMA device",
            "via: the interface, a slash",
            "a link joins two different nodes",
            "port: required",
        ],
    );
    check(
        &json(
            r#""links":[{"name":"l1","kind":"cx5","ends":[{"node":"m1","device":"a+b","via":"x+y+z","port":65535,"gid":0},{"node":"zz","device":"d","via":"v","port":1}]}]}"#,
        ),
        &[
            "takes one device, no bond",
            "via: the interface",
            "past 65535",
            "no node is named \"zz\"",
        ],
    );
    check(
        &json(r#""links":[{"name":"l1","ends":[{"node":"m1"}]}]}"#),
        &["ends: two objects"],
    );
    check(&json(r#""links":{}}"#), &["links: must be an array"]);
    let twice = r#"{"name":"l1","ends":[{"node":"m1","device":"d1","via":"v","port":1},{"node":"m2","device":"d1","via":"v","port":1}]}"#;
    check(
        &json(&format!(
            r#""links":[{twice},{{"name":"l1","ends":[{{"node":"m2","device":"d2","via":"v","port":2}},{{"node":"m1","device":"d2","via":"v","port":2}}]}}]}}"#
        )),
        &["\"l1\" is used twice", "already joined by link \"l1\""],
    );
    check(
        &json(&format!(
            r#""links":[{twice},{{"name":"l2","ends":[{{"node":"m1","device":"d1","via":"v","port":2}},{{"node":"c1","device":"d2","via":"v","port":2}}]}}]}}"#
        )),
        &["m1's d1 already carries link \"l1\""],
    );
    check(
        &top(
            r#""nodes":[{"name":"m1","address":"h","backend":"metal","library":"lib/libmcdma-fabric.dylib"},{"name":"m2","address":"h","backend":"metal","library":7}]}"#,
        ),
        &[
            "nodes[0] (m1).library: libmcdma-fabric's absolute path",
            "nodes[1] (m2).library",
        ],
    );
}

/// `config_test.zig:181`: a disaggregated model's per-node paths need cover
/// only its prefill and decode nodes, which run it.
#[test]
fn a_disaggregated_models_per_node_paths_need_cover_only_its_prefill_and_decode_nodes() {
    let paths = r#""models":{"q":{"path":{"c1":"/m/q","m1":"/data/q"},"mode":"disaggregated","prefill":["c1"],"decode":["m1"]}}}"#;
    check(&json(paths), &[]);
    check(
        &json(
            r#""models":{"q":{"path":{"c1":"/m/q"},"mode":"disaggregated","prefill":["c1"],"decode":["m1"]}}}"#,
        ),
        &["models.q.path: no path for node m1"],
    );
    // a converged model's still need every node of the model
    check(
        &json(r#""models":{"k":{"path":{"m1":"/m/k"},"nodes":["m1","m2"]}}}"#),
        &["models.k.path: no path for node m2"],
    );
}

/// `config_test.zig:189`: a node's "bin" is an absolute path the launch can
/// run as written; a relative path or shell syntax is refused by name.
#[test]
fn a_nodes_bin_is_an_absolute_path_the_launch_can_run_as_written() {
    let ok = top(
        r#""nodes":[{"name":"g1","address":"h","backend":"cuda","bin":"/home/tf/.local/bin/tensorfold"},{"name":"m1","address":"h","backend":"metal"}]}"#,
    );
    check(&ok, &[]);
    let mut probs = Problems::default();
    let c = parse(&ok, &mut probs).expect("the node parses");
    assert_eq!(
        c.nodes[0].bin.as_deref(),
        Some("/home/tf/.local/bin/tensorfold")
    );
    assert_eq!(None, c.nodes[1].bin.as_deref());
    let out = launch::write_json(&c);
    let mut again = Problems::default();
    assert_eq!(
        c.nodes[0].bin.as_deref(),
        parse(&out, &mut again)
            .expect("the written file parses")
            .nodes[0]
            .bin
            .as_deref()
    );
    for bad in [
        "tensorfold",
        "bin/tensorfold",
        "/opt/tf bin/tensorfold",
        "/opt/tf/tensorfold;reboot",
        "/",
        "",
    ] {
        let text = top(&format!(
            r#""nodes":[{{"name":"g1","address":"h","backend":"cuda","bin":"{bad}"}}]}}"#
        ));
        let mut p = Problems::default();
        assert_eq!(parse(&text, &mut p).err(), Some(ConfigError::Invalid));
        assert!(
            p.list
                .first()
                .is_some_and(|m| m
                    .contains("nodes[0] (g1).bin: the absolute path of that node's tensorfold")),
            "{bad}: {}",
            p.list.join("\n")
        );
    }
}

/// `config_test.zig:211`: a declared link changes no refusal.
#[test]
fn a_declared_link_changes_no_refusal_metal_and_cuda_in_one_tensor_parallel_group_stay_refused() {
    let mut linked = String::from(TOP);
    linked.push_str(MACS);
    linked.push_str(r#""links":[{"name":"l1","kind":"cx5","ends":[{"node":"m1","device":"rdma_mcrdma0","via":"en7/192.0.2.2","port":7490,"gid":0},{"node":"c1","device":"rocep1s0f1","via":"enp1/192.0.2.1","port":7490,"gid":1}]}],"#);
    check(
        &format!(r#"{linked}"models":{{"k":{{"path":"/m","nodes":["m1","c1"]}}}}}}"#),
        &["different bits"],
    );
    check(
        &format!(
            r#"{linked}"models":{{"k":{{"path":"/m","nodes":["m1","c1"],"parallel":{{"tensor":2}}}}}}}}"#
        ),
        &["different bits"],
    );
    check(
        &format!(
            r#"{linked}"models":{{"k":{{"path":"/m","nodes":["m1","c1"],"mode":"disaggregated","prefill":["c1"],"decode":["c1"]}}}}}}"#
        ),
        &["both a prefill and a decode"],
    );
    check(
        &format!(
            r#"{linked}"models":{{"k":{{"path":"/m","nodes":["m1","c1"],"mode":"disaggregated","prefill":["c1"],"decode":["m1"]}}}}}}"#
        ),
        &[],
    );
}

/// `config_test.zig:219`: cluster init's writer keeps a node's library and
/// every link, and the file parses back the same.
#[test]
fn cluster_inits_writer_keeps_a_nodes_library_and_every_link_and_parses_back_the_same() {
    let mut probs = Problems::default();
    let c = parse(EXAMPLE, &mut probs).expect("the example parses");
    let out = launch::write_json(&c);
    let mut again = Problems::default();
    let back = parse(&out, &mut again).expect("the written file parses");
    assert_eq!(c.nodes[0].library, back.nodes[0].library);
    assert_eq!(None, back.nodes[1].library);
    assert_eq!(c.links.len(), back.links.len());
    let x = &c.links[0];
    let y = &back.links[0];
    assert_eq!(x.name, y.name);
    assert_eq!(x.kind, y.kind);
    assert_eq!(x.mtu, y.mtu);
    for (p, q) in x.ends.iter().zip(y.ends.iter()) {
        assert_eq!(p.node, q.node);
        assert_eq!(p.device, q.device);
        assert_eq!(p.via, q.via);
        assert_eq!(p.port, q.port);
        assert_eq!(p.gid, q.gid);
    }
    let none = Config {
        name: "x".to_string(),
        nodes: c.nodes[1..2].to_vec(),
        models: Vec::new(),
        ..Config::default()
    };
    let written = launch::write_json(&none);
    assert!(!written.contains("\"links\""));
    assert!(!written.contains("\"library\""));
}

/// Port-added: the vision flag's type and a non-object `models` map are
/// named (the first mirrors the `:93` broken-file case not spelled inline in
/// `config.rs`, the second matches `config.zig`'s models reader).
#[test]
fn a_non_bool_vision_flag_and_a_non_object_models_map_are_named() {
    check(
        &json(r#""models":{"k":{"path":"/m","nodes":["c1"],"vision":"yes"}}}"#),
        &["vision: true or false"],
    );
    check(
        &json(r#""models":[]}"#),
        &["models: must be an object keyed by model id"],
    );
}
