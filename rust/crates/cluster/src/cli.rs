//! `tensorfold cluster init|check|status`, `tensorfold serve [MODEL]
//! --cluster FILE` and `tensorfold node`.
//!
//! Port of `zig/src/cluster/cli.zig` (251 lines). The Env's writers ride
//! the port's owned Strings; the runner rides the port's trait.

use crate::bringup;
use crate::budget;
use crate::cli_model;
use crate::config;
use crate::launch;
use crate::status;
use crate::node;
use crate::plan;
use crate::topology;

/// The commands' environment (upstream cli.zig:14 Env — the writers are
/// the port's owned Strings).
pub struct Env<'a> {
    pub out: &'a mut String,
    pub err: &'a mut String,
    pub runner: &'a mut dyn launch::Runner,
}

pub const USAGE: &str = "\
usage: tensorfold cluster init --node NAME=ADDRESS[@VIA]... [--cuda NAME]... [--ssh-user U] [--ssh-key FILE] [--name CLUSTER] [--probes DIR]
       tensorfold cluster check --cluster FILE [--model ID] [--model-config FILE [--model-files FILE]] [--probe | --probes DIR]
       tensorfold cluster status --cluster FILE [--model ID] [--probe | --probes DIR]
       tensorfold serve [MODEL] --cluster FILE [--leader NAME] [--dry-run] [--model-config FILE [--model-files FILE]] [--probes DIR]
       tensorfold node --name NAME --cluster FILE [--leader NAME] [--model ID] [--probes DIR]
--probes DIR reads each node's probe output from DIR/NAME/ and records launches in DIR/launches.log (fake hosts).
";

/// The commands this module serves: cluster, node, and serve with
/// --cluster (upstream cli.zig:33 wants).
pub fn wants(args: &[&str]) -> bool {
    if args.is_empty() {
        return false;
    }
    if args[0] == "cluster" || args[0] == "node" {
        return true;
    }
    if args[0] != "serve" {
        return false;
    }
    args[1..]
        .iter()
        .any(|x| *x == "--cluster" || x.starts_with("--cluster="))
}

/// The exit code: 0 ok, 1 refused or invalid, 2 usage, 3 the MCDMA
/// endpoints are not linked into this build (upstream cli.zig:42 run).
pub fn run(env: &mut Env, args: &[&str]) -> u8 {
    let dir = flag(args, "--probes").map(|d| d.to_string());
    let mut saved = dir.map(|d| launch::Saved::new(&d));
    inner(env, args, &mut saved)
}

/// The walk after the --probes runner swap (the tests drive it with
/// their own env).
fn inner(env: &mut Env, args: &[&str], saved: &mut Option<launch::Saved>) -> u8 {
    // the probes' runner rides the saved hosts when --probes is set (the
    // resolved runner rides the env's raw address, the erased pattern;
    // the env outlives every walk)
    let env_ptr: *mut Env = env;
    let runner: &mut dyn launch::Runner = match saved.as_mut() {
        Some(s) => s,
        None => unsafe { (*env_ptr).runner },
    };
    if args.is_empty() {
        return bad(env);
    }
    if args[0] == "cluster" && args.len() >= 2 {
        if args[1] == "init" {
            return init_cmd(env, &args[2..], runner);
        }
        if args[1] == "check" {
            return check_cmd(env, &args[2..], false, runner);
        }
        if args[1] == "status" {
            return check_cmd(env, &args[2..], true, runner);
        }
    }
    if args[0] == "serve" {
        return serve_cmd(env, &args[1..], runner);
    }
    if args[0] == "node" {
        return node_cmd(env, &args[1..], runner);
    }
    bad(env)
}

fn bad(env: &mut Env) -> u8 {
    env.err.push_str(USAGE);
    2
}

pub(crate) fn flag<'a>(args: &'a [&'a str], name: &str) -> Option<&'a str> {
    for (i, x) in args.iter().enumerate() {
        if *x == name && i + 1 < args.len() {
            return Some(args[i + 1]);
        }
        if x.starts_with(name) && x.len() > name.len() && x.as_bytes()[name.len()] == b'=' {
            return Some(&x[name.len() + 1..]);
        }
    }
    None
}

fn has(args: &[&str], name: &str) -> bool {
    args.contains(&name)
}

/// The outputs' substring check (the tests' helper).
#[cfg(test)]
fn has_text(text: &str, needle: &str) -> bool {
    let found = text.contains(needle);
    if !found {
        eprintln!("missing {needle:?} in:\n{text}");
    }
    found
}

/// The source's runner: the saved hosts' when --probes is set, else the
/// env's (upstream cli.zig:95 source).
fn init_cmd(env: &mut Env, args: &[&str], runner: &mut dyn launch::Runner) -> u8 {
    let mut nodes: Vec<config::Node> = Vec::new();
    let mut i = 0usize;
    while i + 1 < args.len() {
        if args[i] != "--node" {
            i += 1;
            continue;
        }
        let spec = args[i + 1];
        let Some(eq) = spec.find('=') else {
            return bad(env);
        };
        let rest = &spec[eq + 1..];
        let at = rest.find('@');
        let (address, via) = match at {
            Some(k) => (&rest[..k], Some(rest[k + 1..].to_string())),
            None => (rest, None),
        };
        nodes.push(config::Node {
            name: spec[..eq].to_string(),
            address: address.to_string(),
            via,
            backend: node::Backend::Metal,
            ..config::Node::default()
        });
        i += 1;
    }
    let mut i = 0usize;
    while i + 1 < args.len() {
        if args[i] == "--cuda" {
            for n in &mut nodes {
                if n.name == args[i + 1] {
                    n.backend = node::Backend::Cuda;
                }
            }
        }
        i += 1;
    }
    if nodes.is_empty() {
        return bad(env);
    }
    let c = config::Config {
        name: flag(args, "--name").unwrap_or("cluster").to_string(),
        ssh: config::Ssh {
            user: flag(args, "--ssh-user").map(|s| s.to_string()),
            key: flag(args, "--ssh-key").map(|s| s.to_string()),
        },
        nodes,
        links: Vec::new(),
        models: Vec::new(),
    };
    let mut probs = config::Problems::default();
    config::validate(&c, &mut probs);
    if !probs.ok() {
        return problems(env, &probs);
    }
        let found = launch::discover(runner, &c);
    match found {
        Ok(f) => {
            env.out.push_str(&launch::write_json(&f.config));
            0
        }
        Err(_) => 1,
    }
}

fn problems(env: &mut Env, probs: &config::Problems) -> u8 {
    for p in &probs.list {
        env.err.push_str(p);
        env.err.push('\n');
    }
    1
}

/// The loaded cluster file (upstream cli.zig:131 Loaded).
struct Loaded {
    config: config::Config,
    json: String,
}

fn load(env: &mut Env, args: &[&str]) -> Option<Loaded> {
    let path = flag(args, "--cluster")?;
    let json = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            env.err.push_str(&format!("{path}: {e}\n"));
            return None;
        }
    };
    let mut probs = config::Problems::default();
    match config::parse(&json, &mut probs) {
        Ok(c) => Some(Loaded { config: c, json }),
        Err(_) => {
            let _ = problems(env, &probs);
            None
        }
    }
}

fn source<'s>(
    runner: &'s mut dyn launch::Runner,
    args: &[&str],
    shape_path: Option<&'s str>,
    files_path: Option<&'s str>,
) -> cli_model::Source<'s> {
    cli_model::Source {
        runner,
        live: has(args, "--probe") || flag(args, "--probes").is_some(),
        shape_path,
        files_path,
    }
}

#[allow(clippy::too_many_arguments)]
fn check_cmd(
    env: &mut Env,
    args: &[&str],
    show_nodes: bool,
    runner: &mut dyn launch::Runner,
) -> u8 {
    let Some(l) = load(env, args) else {
        return 1;
    };
    let c = l.config;
    let shape_path = flag(args, "--model-config");
    let files_path = flag(args, "--model-files");
    let mut src = source(runner, args, shape_path, files_path);
    if show_nodes {
        let names: Vec<String> = c.nodes.iter().map(|n| n.name.clone()).collect();
        let invs = match cli_model::inventories(&mut unsafe { src_of(&mut src) }, &c, &names) {
            Ok(i) => i,
            Err(e) => return report_err(env, &e),
        };
        env.out.push_str(&status::nodes(&invs));
        if src.live {
            let es = topology::edges(&invs);
            env.out.push_str(&status::links(&invs, &es));
        }
    }
    let mut code = 0u8;
    for m in &c.models {
        if let Some(want) = flag(args, "--model") {
            if want != m.id {
                continue;
            }
        }
        let mode = match m.mode {
            plan::Mode::Converged => "converged",
            plan::Mode::Disaggregated => "disaggregated",
        };
        env.out.push_str(&format!(
            "\nmodel {}: {}, {} nodes\n",
            m.id,
            mode,
            m.nodes.len()
        ));
        if m.mode == plan::Mode::Disaggregated {
            env.out.push_str(&format!(
                "prefill on {} nodes, decode on {}: KV handoff over MCDMA; outside the exactness contract (a prefill computed elsewhere is not this node's own)\n",
                m.prefill.len(),
                m.decode.len()
            ));
            continue;
        }
        let invs = match cli_model::inventories(&mut unsafe { src_of(&mut src) }, &c, &m.nodes) {
            Ok(i) => i,
            Err(e) => return report_err(env, &e),
        };
        let pl = match cli_model::plan_model(&src, m, &invs) {
            Ok(p) => p,
            Err(e) => {
                env.out
                    .push_str(&format!("not planned: {e:?}\n"));
                continue;
            }
        };
        env.out.push_str(&status::placement(&pl.p, &pl.needs, &pl.fits));
        env.out.push_str(&cli_model::summary(&pl, m));
        env.out.push_str(&status::costs(&pl.p, &pl.needs, &pl.shape, m.context));
        if !budget::all_fit(&pl.fits) {
            code = 1;
        }
    }
    if show_nodes {
        env.out
            .push_str("\nload progress: no cluster is running from this host\n");
    }
    code
}

/// (the source's reborrow shim: the Source's fields are all borrows)
/// (the source's reborrow shim: the Source's fields are all borrows)
unsafe fn src_of<'a>(src: *mut cli_model::Source<'a>) -> cli_model::Source<'a> {
    // Safety: the caller holds the source alive; the runner's raw
    // pointer rides the same erased pattern
    unsafe {
        cli_model::Source {
            runner: &mut *(*src).runner,
            live: (*src).live,
            shape_path: (*src).shape_path,
            files_path: (*src).files_path,
        }
    }
}

fn report_err(env: &mut Env, err: &std::io::Error) -> u8 {
    env.err.push_str(&format!(
        "{err}: give memory_gb for every node, or pass --probe or --probes DIR\n"
    ));
    1
}

fn serve_cmd(env: &mut Env, args: &[&str], runner: &mut dyn launch::Runner) -> u8 {
    let Some(l) = load(env, args) else {
        return bad(env);
    };
    let c = l.config;
    let id = if !args.is_empty() && !args[0].starts_with("--") {
        args[0].to_string()
    } else if c.models.len() == 1 {
        c.models[0].id.clone()
    } else {
        return bad(env);
    };
    let Some(m) = c.model(&id).cloned() else {
        env.err.push_str(&format!("no model \"{id}\" in the cluster file\n"));
        return 1;
    };
    let leader = flag(args, "--leader").unwrap_or(&m.nodes[0]).to_string();
    let code = check_cmd(env, args, false, runner);
    if code != 0 {
        return code;
    }
    let fake = flag(args, "--probes").is_some();
    let started = launch::launch(
        runner,
        &c,
        &l.json,
        &m,
        &leader,
        has(args, "--dry-run") || !fake,
    );
    let started = match started {
        Ok(s) => s,
        Err(_) => return 1,
    };
    env.out.push_str(&format!(
        "\nleader {leader}; the control step starts tensorfold node over key-only ssh on:"
    ));
    for s in &started {
        env.out.push_str(&format!(" {}{}", s.name, if s.ok { "" } else { " (FAILED)" }));
    }
    env.out.push('\n');
    if started.iter().any(|s| !s.ok) {
        return 1;
    }
    if !fake {
        env.err.push_str(
            "this build does not link the MCDMA endpoints: no node was started, and nothing runs over TCP\n",
        );
        return if has(args, "--dry-run") { 0 } else { 3 };
    }
    let shape_path = flag(args, "--model-config");
    let files_path = flag(args, "--model-files");
    let mut src = source(runner, args, shape_path, files_path);
    let invs = match cli_model::inventories(&mut unsafe { src_of(&mut src) }, &c, &m.nodes) {
        Ok(i) => i,
        Err(e) => return report_err(env, &e),
    };
    let pl = match cli_model::plan_model(&src, &m, &invs) {
        Ok(p) => p,
        Err(e) => {
            env.out.push_str(&format!("not planned: {e:?}\n"));
            return 1;
        }
    };
    match bringup::simulate(&invs, &topology::edges(&invs), pl.p.digest) {
        Ok(r) => {
            env.out.push_str(&format!(
                "fake cluster up: {} nodes agree on plan {:016x} (leader {:x}, epoch {}) after {} ms simulated; rounds need the real endpoints and kernels\n",
                r.nodes, r.plan, r.leader, r.epoch, r.agreed_ms
            ));
            0
        }
        Err(e) => {
            env.err
                .push_str(&format!("the fake cluster did not come up: {e:?}\n"));
            1
        }
    }
}

fn node_cmd(env: &mut Env, args: &[&str], runner: &mut dyn launch::Runner) -> u8 {
    let Some(l) = load(env, args) else {
        return bad(env);
    };
    let Some(name) = flag(args, "--name") else {
        return bad(env);
    };
    let Some(i) = l.config.find(name) else {
        env.err.push_str(&format!("no node \"{name}\" in the cluster file\n"));
        return 1;
    };
    let inv = match launch::inventory(runner, &l.config, &l.config.nodes[i], true) {
        Ok(inv) => inv,
        Err(_) => return 1,
    };
    env.out.push_str(&status::nodes(std::slice::from_ref(&inv)));
    env.err
        .push_str("node: joining needs the MCDMA endpoints, which this build does not link\n");
    3
}

/// Runs commands with std::process (ssh for remote hosts, /bin/sh for
/// this one) (upstream cli.zig:231 System).
pub struct System;

impl launch::Runner for System {
    fn run(&mut self, _name: &str, argv: &[&str]) -> Result<launch::Output, std::io::Error> {
        let res = std::process::Command::new(argv[0])
            .args(&argv[1..])
            .output()?;
        let code = res.status.code().unwrap_or(255) as u8;
        Ok(launch::Output {
            code,
            stdout: String::from_utf8_lossy(&res.stdout).into_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe_fixtures;

    /// GLM-5.3's config as the lead gave it; head dims, vocab and
    /// indexer heads assumed as DeepSeek-V3.2's (upstream cli_test.zig:8
    /// glm53_config).
    pub const GLM53_CONFIG: &str = r#"{ "model_type": "glm_moe_dsa", "hidden_size": 6144, "num_hidden_layers": 78, "vocab_size": 151552,
      "num_attention_heads": 64, "num_key_value_heads": 64, "q_lora_rank": 2048, "kv_lora_rank": 512,
      "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256, "n_routed_experts": 256,
      "num_experts_per_tok": 8, "n_shared_experts": 1, "moe_intermediate_size": 2048, "first_k_dense_replace": 3,
      "intermediate_size": 12288, "num_nextn_predict_layers": 1, "index_topk": 2048, "index_n_heads": 32,
      "index_head_dim": 128, "max_position_embeddings": 202752,
      "quantization_config": { "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128] } }"#;

    struct Run {
        out: String,
        err: String,
        code: u8,
    }

    /// The cli's run over the real System runner (the ssh calls fail on
    /// the test host unless --probes routes them to the saved files).
    fn run(args: &[&str]) -> Run {
        let mut out = String::new();
        let mut err = String::new();
        let mut sys = System;
        let mut env = Env {
            out: &mut out,
            err: &mut err,
            runner: &mut sys,
        };
        let code = run_env(&mut env, args);
        Run { out, err, code }
    }

    fn run_env(env: &mut Env, args: &[&str]) -> u8 {
        // (the same walk cli::run takes; the tests need the saved-host
        // runner swap which run's --probes flag does)
        let dir = crate::cli::flag(args, "--probes").map(|d| d.to_string());
        let mut saved = dir.map(|d| launch::Saved::new(&d));
        inner(env, args, &mut saved)
    }

    fn has(text: &str, needle: &str) -> bool {
        let found = text.contains(needle);
        if !found {
            eprintln!("missing {needle:?} in:\n{text}");
        }
        found
    }


    #[test]
    fn four_fake_hosts_init_discovers_the_mesh_check_plans_glm53_serve_brings_the_cluster_up_in_process() {
        // upstream cli_test.zig:59's test
        let root = std::env::temp_dir().join(format!(
            "tf-cli-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let names = ["s1", "s2", "s3", "s4"];
        probe_fixtures::write_hosts(&root, &names, &probe_fixtures::MESH4).unwrap();
        let root_s = root.to_str().unwrap();
        let init = run(&[
            "cluster",
            "init",
            "--node",
            "s1=192.0.2.10",
            "--node",
            "s2=s2.local@s1",
            "--node",
            "s3=s3.local@s1",
            "--node",
            "s4=s4.local@s1",
            "--ssh-user",
            "tf",
            "--ssh-key",
            "/keys/k",
            "--name",
            "lab",
            "--probes",
            root_s,
        ]);
        assert_eq!(init.code, 0);
        assert!(has(&init.out, "\"peer\": \"s4\""));
        // the models injected after the nodes' block (the test's shape)
        let at = init.out.rfind(",\n  \"models\"").expect("the models");
        let models = ", \"models\": { \"glm-5.3\": { \"path\": \"/models/glm53\", \"parallel\": { \"tensor\": 4, \"expert\": 4 }, \"streams\": 32, \"context\": 8192 } } }\n";
        let json = format!("{}{}", &init.out[..at], models);
        let cluster_file = root.join("cluster.json");
        std::fs::write(&cluster_file, &json).unwrap();
        let glm_file = root.join("glm.json");
        std::fs::write(&glm_file, GLM53_CONFIG).unwrap();
        let check = run(&[
            "cluster",
            "check",
            "--cluster",
            cluster_file.to_str().unwrap(),
            "--model-config",
            glm_file.to_str().unwrap(),
            "--probes",
            root_s,
        ]);
        assert_eq!(check.code, 0);
        assert!(
            has(&check.out, "layout: tensor 4 x pipeline 1")
                && has(&check.out, "admission: experts spread, MLA by")
                && has(&check.out, "128 rows")
        );
        let status = run(&[
            "cluster",
            "status",
            "--cluster",
            cluster_file.to_str().unwrap(),
            "--model-config",
            glm_file.to_str().unwrap(),
            "--probes",
            root_s,
        ]);

        assert!(has(&status.out, "shape: mesh, 6 links"));
        let serve = run(&[
            "serve",
            "--cluster",
            cluster_file.to_str().unwrap(),
            "--model-config",
            glm_file.to_str().unwrap(),
            "--probes",
            root_s,
        ]);
        assert_eq!(serve.code, 0);
        assert!(has(&serve.out, "fake cluster up: 4 nodes agree on plan"));
        let launches = std::fs::read_to_string(root.join("launches.log")).unwrap();
        assert_eq!(launches.matches("tensorfold node --name").count(), 3);
        assert!(launches.contains(
            "ProxyCommand=ssh -i /keys/k -o IdentitiesOnly=yes -o BatchMode=yes -W %h:%p tf@192.0.2.10"
        ));
        let node = run(&[
            "node",
            "--name",
            "s3",
            "--cluster",
            cluster_file.to_str().unwrap(),
            "--probes",
            root_s,
        ]);
        assert_eq!(node.code, 3);
        assert!(has(&node.out, "s3 ") && has(&node.err, "MCDMA endpoints"));
        let real = run(&[
            "serve",
            "--cluster",
            cluster_file.to_str().unwrap(),
            "--model-config",
            glm_file.to_str().unwrap(),
        ]);
        assert_eq!(real.code, 3);
        assert!(has(&real.err, "nothing runs over TCP"));
        assert_eq!(run(&["bogus"]).code, 2);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn only_cluster_node_and_serve_cluster_belong_to_the_cluster_commands() {
        // upstream cli_test.zig:35's test
        assert!(wants(&["cluster", "check"]) && wants(&["node", "--name", "x"]));
        assert!(
            wants(&["serve", "m", "--cluster", "c.json"])
                && wants(&["serve", "--cluster=c.json"])
        );
        assert!(
            !wants(&["serve", "m", "--port", "9"])
                && !wants(&["run", "m"])
                && !wants(&[])
        );
    }
}

#[cfg(test)]
mod k3_tests {
    use super::*;

    struct Run {
        out: String,
        err: String,
        code: u8,
    }

    fn run_cli(args: &[&str]) -> Run {
        let mut out = String::new();
        let mut err = String::new();
        let mut sys = System;
        let mut env = Env {
            out: &mut out,
            err: &mut err,
            runner: &mut sys,
        };
        let dir = flag(args, "--probes").map(|d| d.to_string());
        let mut saved = dir.map(|d| launch::Saved::new(&d));
        let code = inner(&mut env, args, &mut saved);
        Run { out, err, code }
    }

    const STUDIOS: &str = r#"{ "schema": "tensorfold-cluster/1", "cluster": "studios", "ssh": { "user": "tf", "key": "/keys/cluster" },
      "nodes": [ { "name": "node-a", "address": "192.0.2.10", "backend": "metal", "chip": "Apple M3 Ultra", "memory_gb": 512 },
                 { "name": "node-b", "address": "node-b", "via": "node-a", "backend": "metal", "chip": "Apple M3 Ultra", "memory_gb": 512 },
                 { "name": "node-c", "address": "node-c", "via": "node-a", "backend": "metal", "chip": "Apple M3 Ultra", "memory_gb": 512 },
                 { "name": "node-d", "address": "node-d", "via": "node-a", "backend": "metal", "chip": "Apple M3 Ultra", "memory_gb": 512, "gpu_limit_gb": 300 } ],
      "models": { "kimi-k3": { "path": "/models/Kimi-K3", "parallel": { "tensor": 4, "pipeline": 1, "expert": 4 }, "drafter": { "path": "/models/k3-drafter", "size_gb": 4 } } } }"#;

    #[test]
    fn check_plans_k3_from_its_config_and_hub_file_list_and_names_the_raise_a_low_node_needs() {
        // upstream cli_test.zig:100's test, gated on TF_K3_DIR
        let Ok(dir) = std::env::var("TF_K3_DIR") else {
            return;
        };
        let root = std::env::temp_dir().join(format!(
            "tf-cli-k3-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("cluster.json"), STUDIOS).unwrap();
        let cluster_path = root.join("cluster.json");
        let cfg = format!("{dir}/config.json");
        let files = format!("{dir}/files.tsv");
        let check = run_cli(&[
            "cluster",
            "check",
            "--cluster",
            cluster_path.to_str().unwrap(),
            "--model-config",
            cfg.as_str(),
            "--model-files",
            files.as_str(),
        ]);
        assert_eq!(check.code, 1);
        assert!(has_text(&check.out, "sudo sysctl iogpu.wired_limit_mb="));
        assert!(has_text(&check.out, "node node-d"));
        let serve = run_cli(&[
            "serve",
            "kimi-k3",
            "--cluster",
            cluster_path.to_str().unwrap(),
            "--model-config",
            cfg.as_str(),
            "--model-files",
            files.as_str(),
        ]);
        assert_eq!(serve.code, 1);
        // the fixed gpu limit: the serve's check passes, then the
        // no-endpoints refusal
        let fixed = STUDIOS.replace(", \"gpu_limit_gb\": 300", "");
        std::fs::write(&cluster_path, fixed).unwrap();
        let serve = run_cli(&[
            "serve",
            "--cluster",
            cluster_path.to_str().unwrap(),
            "--model-config",
            cfg.as_str(),
            "--model-files",
            files.as_str(),
        ]);
        assert_eq!(serve.code, 3);
        assert!(has_text(&serve.err, "MCDMA endpoints") && has_text(&serve.out, "node-d"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
