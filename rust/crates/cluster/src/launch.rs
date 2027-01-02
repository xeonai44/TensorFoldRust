//! The control step over key-only ssh: read-only probes, `cluster init`,
//! and starting `tensorfold node`; never the data plane.
//!
//! Port of `zig/src/cluster/launch.zig` (176 lines). The runner rides the
//! port's trait (tests swap in the fake); the ssh argv walk and the
//! cluster.json writer are the same byte shapes.

use crate::config;
use crate::node;
use crate::probe;
use crate::topology;
use std::path::Path;

/// One command's output (upstream launch.zig:10 Output).
#[derive(Clone, Debug)]
pub struct Output {
    pub code: u8,
    pub stdout: String,
}

/// Runs a command for node `name` (over ssh, or locally) and returns its
/// exit code and stdout; tests swap in a fake (upstream launch.zig:13
/// Runner — the port's trait, the ctx pointer is `self`).
pub trait Runner {
    fn run(&mut self, name: &str, argv: &[&str]) -> Result<Output, std::io::Error>;
}

/// Fake hosts: each node's probe output read from DIR/NAME/`<tool>`.txt,
/// and node launches appended to DIR/launches.log (upstream launch.zig:19
/// Saved).
pub struct Saved {
    pub dir: String,
    pub launches: Vec<(String, String)>,
}

impl Saved {
    pub fn new(dir: &str) -> Saved {
        Saved {
            dir: dir.to_string(),
            launches: Vec::new(),
        }
    }
}

impl Runner for Saved {
    fn run(&mut self, name: &str, argv: &[&str]) -> Result<Output, std::io::Error> {
        const FILES: [(&str, &str); 5] = [
            ("sysctl", "sysctl.txt"),
            ("system_profiler SPDisplaysDataType", "displays.txt"),
            ("system_profiler SPThunderboltDataType", "thunderbolt.txt"),
            ("ibv_devinfo", "ibv_devinfo.txt"),
            ("df", "df.txt"),
        ];
        let cmd = argv[argv.len() - 1];
        if cmd.contains("tensorfold node") {
            let line = format!("{}: {}\n", name, argv.join(" "));
            self.launches.push((name.to_string(), argv.join(" ")));
            use std::io::Write;
            let path = Path::new(&self.dir).join("launches.log");
            let mut log = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            log.write_all(line.as_bytes())
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            return Ok(Output {
                code: 0,
                stdout: "started 0\n".to_string(),
            });
        }
        for (tool, file) in FILES {
            if cmd.starts_with(tool) {
                let path = Path::new(&self.dir).join(name).join(file);
                match std::fs::read_to_string(&path) {
                    Ok(text) => {
                        return Ok(Output {
                            code: 0,
                            stdout: text,
                        })
                    }
                    Err(_) => {
                        return Ok(Output {
                            code: 1,
                            stdout: String::new(),
                        })
                    }
                }
            }
        }
        Ok(Output {
            code: 127,
            stdout: String::new(),
        })
    }
}

/// ssh with only the key: no passwords, no prompts; nodes with `via` go
/// through their jump host (upstream launch.zig:57 sshArgv).
pub fn ssh_argv(c: &config::Config, n: &config::Node, remote: &str) -> Vec<String> {
    let mut argv: Vec<String> = vec!["ssh".to_string()];
    if let Some(k) = &c.ssh.key {
        argv.push("-i".to_string());
        argv.push(k.clone());
    }
    argv.push("-o".to_string());
    argv.push("IdentitiesOnly=yes".to_string());
    argv.push("-o".to_string());
    argv.push("BatchMode=yes".to_string());
    argv.push("-o".to_string());
    argv.push("ConnectTimeout=15".to_string());
    if let Some(via) = &n.via {
        if let Some(j) = c.find(via).map(|i| &c.nodes[i]) {
            let key = c
                .ssh
                .key
                .as_ref()
                .map(|k| format!("-i {k} "))
                .unwrap_or_default();
            argv.push("-o".to_string());
            argv.push(format!(
                "ProxyCommand=ssh {}-o IdentitiesOnly=yes -o BatchMode=yes -W %h:%p {}",
                key,
                target(c, j)
            ));
        }
    }
    argv.push(target(c, n));
    argv.push(remote.to_string());
    argv
}

fn target(c: &config::Config, n: &config::Node) -> String {
    match &c.ssh.user {
        Some(u) => format!("{u}@{}", n.address),
        None => n.address.clone(),
    }
}

/// The read-only tools each probe runs: nothing installed, written or
/// started (upstream launch.zig:77 mac_probes).
pub const MAC_PROBES: [&str; 5] = [
    "sysctl hw.memsize hw.pagesize iogpu.wired_limit_mb vm.page_free_count vm.page_speculative_count machdep.cpu.brand_string kern.osproductversion",
    "system_profiler SPDisplaysDataType",
    "system_profiler SPThunderboltDataType",
    "ibv_devinfo -v",
    "df -k /System/Volumes/Data",
];

/// One node's inventory from its tools' output, over ssh (or locally when
/// `local`) (upstream launch.zig:86 inventory).
pub fn inventory(
    r: &mut dyn Runner,
    c: &config::Config,
    n: &config::Node,
    local: bool,
) -> Result<node::Inventory, std::io::Error> {
    let mut texts: [Vec<u8>; 5] = Default::default();
    for (i, cmd) in MAC_PROBES.iter().enumerate() {
        let owned: Vec<String> = if local {
            vec!["/bin/sh".to_string(), "-c".to_string(), cmd.to_string()]
        } else {
            ssh_argv(c, n, cmd)
        };
        let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let out = r.run(&n.name, &refs)?;
        if out.code != 0 && !cmd.starts_with("ibv_devinfo") {
            return Err(std::io::Error::other("the probe failed"));
        }
        texts[i] = out.stdout.into_bytes();
    }
    let mut inv = probe::inventory(&probe::Texts {
        name: &n.name,
        sysctl: &texts[0],
        displays: &texts[1],
        thunderbolt: &texts[2],
        devinfo: &texts[3],
        df: &texts[4],
        mount: "/System/Volumes/Data",
    });
    inv.backend = n.backend;
    if let Some(m) = n.memory {
        inv.memory = m;
    }
    if let Some(g) = n.gpu_limit {
        inv.gpu_limit = g;
    }
    Ok(inv)
}

/// The discover result (upstream's inline struct at launch.zig:102).
pub struct Discovered {
    pub config: config::Config,
    pub inventories: Vec<node::Inventory>,
}

/// `cluster init`: every node's inventory and its cables resolved to node
/// names, ready to write and edit (upstream launch.zig:102 discover).
pub fn discover(r: &mut dyn Runner, c: &config::Config) -> Result<Discovered, std::io::Error> {
    let mut invs: Vec<node::Inventory> = Vec::with_capacity(c.nodes.len());
    for n in &c.nodes {
        invs.push(inventory(r, c, n, false)?);
    }
    let es = topology::edges(&invs);
    let mut out = c.clone();
    for (i, n) in out.nodes.iter_mut().enumerate() {
        let inv = &invs[i];
        n.chip = Some(String::from_utf8_lossy(inv.chip.str()).into_owned());
        n.memory = Some(inv.memory);
        n.gpu_limit = Some(inv.gpu_limit);
        let mut ports: Vec<config::Port> = Vec::new();
        for e in &es {
            if e.a as usize == i {
                ports.push(config::Port {
                    device: String::from_utf8_lossy(
                        inv.ports()[e.a_port as usize].device.str(),
                    )
                    .into_owned(),
                    peer: c.nodes[e.b as usize].name.clone(),
                    gbps: e.gbps,
                });
            }
            if e.b as usize == i {
                ports.push(config::Port {
                    device: String::from_utf8_lossy(
                        inv.ports()[e.b_port as usize].device.str(),
                    )
                    .into_owned(),
                    peer: c.nodes[e.a as usize].name.clone(),
                    gbps: e.gbps,
                });
            }
        }
        n.ports = Some(ports);
    }
    Ok(Discovered {
        config: out,
        inventories: invs,
    })
}

/// The remote command that starts this node's agent detached, with the
/// leader's cluster.json written beside it (upstream launch.zig:123
/// nodeCommand).
/// The standard base64 alphabet's encoder (the cluster.json's ride in
/// the node command; upstream uses std.base64).
fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

pub fn node_command(json: &str, name: &str, leader: &str, model: &str) -> String {
    let b64 = base64(json.as_bytes());
    format!(
        "mkdir -p ~/.config/tensorfold ~/.cache/tensorfold && printf %s {b64} | base64 --decode > ~/.config/tensorfold/cluster.json && nohup tensorfold node --name {name} --leader {leader} --model {model} --cluster ~/.config/tensorfold/cluster.json >> ~/.cache/tensorfold/node.log 2>&1 < /dev/null & echo started $!"
    )
}

/// One started node (upstream launch.zig:129 Started).
#[derive(Clone, Debug)]
pub struct Started {
    pub name: String,
    pub argv: Vec<String>,
    pub ok: bool,
}

/// `serve --cluster`: start `tensorfold node` on every model node except
/// the leader (this host) (upstream launch.zig:132 launch).
pub fn launch(
    r: &mut dyn Runner,
    c: &config::Config,
    json: &str,
    model: &config::Model,
    leader: &str,
    dry: bool,
) -> Result<Vec<Started>, std::io::Error> {
    let mut out: Vec<Started> = Vec::new();
    for name in &model.nodes {
        if name == leader {
            continue;
        }
        let Some(ix) = c.find(name) else {
            return Err(std::io::Error::other("unknown node"));
        };
        let n = &c.nodes[ix];
        let cmd = node_command(json, name, leader, &model.id);
        let owned = ssh_argv(c, n, &cmd);
        let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let mut ok = true;
        if !dry {
            let res = r.run(name, &refs)?;
            ok = res.code == 0 && res.stdout.starts_with("started ");
        }
        out.push(Started {
            name: name.clone(),
            argv: owned,
            ok,
        });
    }
    Ok(out)
}

/// Write `c` back out as cluster.json (what `cluster init` prints for the
/// owner to edit) (upstream launch.zig:149 writeJson).
pub fn write_json(c: &config::Config) -> String {
    let mut w = String::new();
    w.push_str(&format!(
        "{{\n  \"schema\": \"{}\",\n  \"cluster\": \"{}\",\n  \"transport\": \"mcdma\",\n",
        config::SCHEMA,
        c.name
    ));
    if c.ssh.user.is_some() || c.ssh.key.is_some() {
        w.push_str("  \"ssh\": {");
        if let Some(u) = &c.ssh.user {
            let comma = if c.ssh.key.is_some() { "," } else { "" };
            w.push_str(&format!(" \"user\": \"{u}\"{comma}"));
        }
        if let Some(k) = &c.ssh.key {
            w.push_str(&format!(" \"key\": \"{k}\""));
        }
        w.push_str(" },\n");
    }
    w.push_str("  \"nodes\": [\n");
    for (i, n) in c.nodes.iter().enumerate() {
        let backend = match n.backend {
            node::Backend::Metal => "metal",
            node::Backend::Cuda => "cuda",
        };
        w.push_str(&format!(
            "    {{ \"name\": \"{}\", \"address\": \"{}\", \"backend\": \"{}\"",
            n.name, n.address, backend
        ));
        if let Some(v) = &n.via {
            w.push_str(&format!(", \"via\": \"{v}\""));
        }
        if let Some(ch) = &n.chip {
            w.push_str(&format!(", \"chip\": \"{ch}\""));
        }
        if let Some(m) = n.memory {
            w.push_str(&format!(
                ", \"memory_gb\": {:.0}",
                m as f64 / node::GIB as f64
            ));
        }
        if let Some(g) = n.gpu_limit {
            w.push_str(&format!(
                ", \"gpu_limit_gb\": {:.1}",
                g as f64 / node::GIB as f64
            ));
        }
        if let Some(l) = &n.library {
            w.push_str(&format!(", \"library\": \"{l}\""));
        }
        if let Some(b) = &n.bin {
            w.push_str(&format!(", \"bin\": \"{b}\""));
        }
        if let Some(ps) = &n.ports {
            w.push_str(",\n      \"ports\": [");
            for (k, p) in ps.iter().enumerate() {
                let comma = if k == 0 { "" } else { ", " };
                w.push_str(&format!(
                    "{comma}{{ \"device\": \"{}\", \"peer\": \"{}\", \"gbps\": {} }}",
                    p.device, p.peer, p.gbps
                ));
            }
            w.push(']');
        } else {
            w.push_str(", \"ports\": \"auto\"");
        }
        let comma = if i + 1 < c.nodes.len() { "," } else { "" };
        w.push_str(&format!(" }}{comma}\n"));
    }
    w.push_str("  ],\n");
    if !c.links.is_empty() {
        w.push_str("  \"links\": [\n");
        for (i, l) in c.links.iter().enumerate() {
            w.push_str(&format!("    {{ \"name\": \"{}\"", l.name));
            if let Some(kind) = l.kind {
                let text = match kind {
                    tensorfold_fabric::rdma::LinkKind::Local => "local",
                    tensorfold_fabric::rdma::LinkKind::Tb5 => "tb5",
                    tensorfold_fabric::rdma::LinkKind::Cx5 => "cx5",
                    tensorfold_fabric::rdma::LinkKind::Nccl => "nccl",
                };
                w.push_str(&format!(", \"kind\": \"{text}\""));
            }
            w.push_str(&format!(", \"mtu\": {},\n      \"ends\": [", l.mtu));
            for (k, e) in l.ends.iter().enumerate() {
                if k > 0 {
                    w.push_str(",\n                ");
                }
                w.push_str(&format!(
                    "{{ \"node\": \"{}\", \"device\": \"{}\", \"via\": \"{}\", \"port\": {}",
                    e.node, e.device, e.via, e.port
                ));
                if let Some(g) = e.gid {
                    w.push_str(&format!(", \"gid\": {g}"));
                }
                w.push_str(" }");
            }
            let comma = if i + 1 < c.links.len() { "," } else { "" };
            w.push_str(&format!("] }}{comma}\n"));
        }
        w.push_str("  ],\n");
    }
    w.push_str("  \"models\": {}\n}\n");
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Problems;
    use crate::probe_fixtures;

    /// The control step's fake: calls captured, the node's probe output
    /// rendered, node launches reported (upstream launch_test.zig:12
    /// Fake).
    struct Fake {
        cables: &'static [probe_fixtures::Cable],
        calls: Vec<Vec<String>>,
        fail: Option<&'static str>,
    }

    impl Runner for Fake {
        fn run(&mut self, name: &str, argv: &[&str]) -> Result<Output, std::io::Error> {
            self.calls.push(argv.iter().map(|s| s.to_string()).collect());
            let host = argv[argv.len() - 2];
            let cmd = argv[argv.len() - 1];
            let Some(at) = host.rfind('@') else {
                return Err(std::io::Error::other("no user"));
            };
            let n = host.as_bytes()[at + 1 + "host".len()] - b'0';
            if name.as_bytes()[1] - b'0' != n {
                return Err(std::io::Error::other("wrong node"));
            }
            if cmd.contains("tensorfold node") {
                if let Some(bad) = self.fail {
                    if cmd.contains(bad) {
                        return Ok(Output {
                            code: 255,
                            stdout: String::new(),
                        });
                    }
                }
                return Ok(Output {
                    code: 0,
                    stdout: "started 4242\n".to_string(),
                });
            }
            let tb = probe_fixtures::render(n, 4, self.cables);
            let text = if cmd.starts_with("sysctl") {
                String::from_utf8_lossy(probe_fixtures::SYSCTL_A).into_owned()
            } else if cmd.contains("SPDisplays") {
                String::from_utf8_lossy(probe_fixtures::DISPLAYS).into_owned()
            } else if cmd.contains("SPThunderbolt") {
                tb.0
            } else if cmd.starts_with("ibv_devinfo") {
                tb.1
            } else {
                String::from_utf8_lossy(probe_fixtures::DF).into_owned()
            };
            Ok(Output {
                code: 0,
                stdout: text,
            })
        }
    }

    const FOUR: &str = r#"{ "schema": "tensorfold-cluster/1", "cluster": "lab", "ssh": { "user": "tf", "key": "/keys/cluster" },
      "nodes": [ { "name": "n0", "address": "host0", "backend": "metal" },
                 { "name": "n1", "address": "host1", "backend": "metal", "via": "n0" },
                 { "name": "n2", "address": "host2", "backend": "metal", "via": "n0" },
                 { "name": "n3", "address": "host3", "backend": "metal", "via": "n0" } ],
      "models": { "m": { "path": "/models/m", "parallel": { "tensor": 4, "expert": 4 } } } }"#;

    const MESH: [probe_fixtures::Cable; 6] = [
        probe_fixtures::Cable { a: 0, a_bus: 1, b: 3, b_bus: 1 },
        probe_fixtures::Cable { a: 0, a_bus: 2, b: 2, b_bus: 2 },
        probe_fixtures::Cable { a: 0, a_bus: 3, b: 1, b_bus: 3 },
        probe_fixtures::Cable { a: 1, a_bus: 1, b: 2, b_bus: 1 },
        probe_fixtures::Cable { a: 1, a_bus: 2, b: 3, b_bus: 2 },
        probe_fixtures::Cable { a: 2, a_bus: 3, b: 3, b_bus: 3 },
    ];

    #[test]
    fn ssh_for_a_node_behind_a_jump_host_is_key_only_and_goes_through_it() {
        // upstream launch_test.zig:42's test
        let mut probs = Problems::default();
        let c = config::parse(FOUR, &mut probs).unwrap();
        let argv = ssh_argv(&c, &c.nodes[2], "true");
        let joined = argv.join(" ");
        assert!(joined.contains("-i /keys/cluster -o IdentitiesOnly=yes -o BatchMode=yes"));
        assert!(joined.contains(
            "ProxyCommand=ssh -i /keys/cluster -o IdentitiesOnly=yes -o BatchMode=yes -W %h:%p tf@host0"
        ));
        assert_eq!(argv[argv.len() - 2], "tf@host2");
        assert!(!joined.contains("assword"));
    }

    #[test]
    fn cluster_init_discovers_four_macs_their_cables_and_memory_and_writes_a_file_that_parses_back() {
        // upstream launch_test.zig:59's test
        let mut probs = Problems::default();
        let c = config::parse(FOUR, &mut probs).unwrap();
        let mut fake = Fake {
            cables: &MESH,
            calls: Vec::new(),
            fail: None,
        };
        let found = discover(&mut fake, &c).unwrap();
        for n in &found.config.nodes {
            assert_eq!(n.ports.as_ref().unwrap().len(), 3);
            assert_eq!(n.memory, Some(512 * node::GIB));
            assert_eq!(n.chip.as_deref(), Some("Apple M3 Ultra"));
        }
        assert_eq!(
            found.config.nodes[0].ports.as_ref().unwrap()[0].peer,
            "n3"
        );
        assert_eq!(fake.calls.len(), 4 * MAC_PROBES.len());
        let written = write_json(&found.config);
        let mut again = Problems::default();
        let back = config::parse(&written, &mut again).unwrap();
        assert_eq!(back.nodes.len(), 4);
        assert_eq!(back.nodes[1].via.as_deref(), Some("n0"));
        assert_eq!(back.nodes[2].ports.as_ref().unwrap().len(), 3);
    }

    #[test]
    fn serve_starts_tensorfold_node_on_every_other_model_node_reports_a_node_that_fails_and_a_dry_run_starts_none() {
        // upstream launch_test.zig:91's test
        let mut probs = Problems::default();
        let c = config::parse(FOUR, &mut probs).unwrap();
        let mut fake = Fake {
            cables: &MESH,
            calls: Vec::new(),
            fail: Some("--name n2"),
        };
        let model = c.model("m").unwrap().clone();
        let started = launch(&mut fake, &c, FOUR, &model, "n0", false).unwrap();
        assert_eq!(started.len(), 3);
        assert!(started[0].ok && !started[1].ok && started[2].ok);
        let cmd = started[0].argv.last().unwrap();
        assert!(cmd.contains("nohup tensorfold node --name n1 --leader n0 --model m"));
        assert!(cmd.contains("base64 --decode > ~/.config/tensorfold/cluster.json"));
        let calls = fake.calls.len();
        let _ = launch(&mut fake, &c, FOUR, &model, "n0", true).unwrap();
        assert_eq!(calls, fake.calls.len());
    }
}
