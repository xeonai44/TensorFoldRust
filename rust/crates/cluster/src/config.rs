//! cluster.json (schema tensorfold-cluster/1): the nodes, how to reach
//! them, and per model its nodes, layout and budgets.
//!
//! Port of `zig/src/cluster/config.zig` (326 lines). The JSON reading
//! rides serde_json (the established reference-implementation note); the
//! problems accumulate as "path: message" strings exactly as upstream's.

use crate::node;
use crate::plan;
use serde_json::Value;
use tensorfold_fabric::rdma::LinkKind;
use tensorfold_fabric::{mcdma, verbs};

pub const SCHEMA: &str = "tensorfold-cluster/1";

/// The ssh settings (upstream config.zig:11 Ssh).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ssh {
    pub user: Option<String>,
    pub key: Option<String>,
}

/// One declared port: its RDMA device and the node its cable reaches
/// (upstream config.zig:14 Port).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Port {
    pub device: String,
    pub peer: String,
    pub gbps: u32,
}

/// One end of an MCDMA link: its node, RDMA device, meeting interface and
/// peer address, exchange port, GID index (upstream config.zig:34 End).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct End {
    pub node: String,
    /// One device, or Thunderbolt members joined with "+".
    pub device: String,
    /// The interface, a slash, then the other end's address on the same
    /// segment ("en7/192.0.2.10").
    pub via: String,
    /// This end's exchange port; the other end's `peer_port`.
    pub port: u16,
    /// None: MCDMA's default (1, or -1 to scan for a bond of more than two
    /// devices); a ConnectX end always gives it.
    pub gid: Option<i32>,
}

impl End {
    /// The GID index MCDMA opens this end with (upstream config.zig:50
    /// gidIndex).
    pub fn gid_index(&self) -> i32 {
        self.gid.unwrap_or_else(|| {
            if self.device.matches('+').count() + 1 > 2 {
                -1
            } else {
                1
            }
        })
    }
}

/// An MCDMA link, declared once: both ends read one name, kind and path MTU;
/// each end's peer port is the other's port (upstream config.zig:56 Link).
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub name: String,
    /// None takes whichever kind connects; Tb5 or Cx5 refuses the other.
    pub kind: Option<LinkKind>,
    /// The RC path MTU, the same on both ends and at most each port's
    /// active MTU.
    pub mtu: i32,
    pub ends: [End; 2],
}

impl Link {
    /// Which end is `name`'s, if either (upstream config.zig:68 endOf).
    pub fn end_of(&self, name: &str) -> Option<usize> {
        self.ends.iter().position(|e| e.node == name)
    }

    /// Whether the link joins nodes `a` and `b`, in either order
    /// (upstream config.zig:73 joins).
    pub fn joins(&self, a: &str, b: &str) -> bool {
        let Some(i) = self.end_of(a) else {
            return false;
        };
        self.ends[1 - i].node == b
    }
}

/// One node's declaration (upstream config.zig:16 Node — the port's
/// owned Strings).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Node {
    pub name: String,
    /// Host or IP for the control step (ssh launch); never the data
    /// plane.
    pub address: String,
    /// A node this one is reached through (its ssh jump host).
    pub via: Option<String>,
    pub backend: node::Backend,
    pub chip: Option<String>,
    pub memory: Option<u64>,
    pub gpu_limit: Option<u64>,
    /// None means discover the ports from the hardware.
    pub ports: Option<Vec<Port>>,
    pub root: Option<String>,
    /// libmcdma-fabric on this node: an absolute path (MCDMA's library is
    /// loaded from no other place).
    pub library: Option<String>,
    /// This node's tensorfold by absolute path; None: `tensorfold` from PATH.
    pub bin: Option<String>,
}

/// The drafter's declaration (upstream config.zig:31 Drafter).
#[derive(Clone, Debug, PartialEq)]
pub struct Drafter {
    pub path: String,
    pub bytes: u64,
    pub head: bool,
}

/// One model's declaration (upstream config.zig:33 Model).
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub id: String,
    /// One path for every node, or per node name.
    pub path: Option<String>,
    pub paths: Vec<(String, String)>,
    pub nodes: Vec<String>,
    pub layout: plan::Layout,
    pub mode: plan::Mode,
    pub prefill: Vec<String>,
    pub decode: Vec<String>,
    pub drafter: Option<Drafter>,
    pub context: u64,
    pub streams: u32,
    pub rows: u32,
    /// Prompt rows a round takes while streams decode; 0 lets admission
    /// size it.
    pub chunk: u32,
    /// MLA attention by heads or by streams; None lets admission choose.
    pub mla: Option<plan::MlaSplit>,
    pub vision: bool,
    pub margin: u64,
}

impl Model {
    /// The path for node `name` (upstream config.zig:54 pathFor).
    pub fn path_for(&self, name: &str) -> Option<&str> {
        for p in &self.paths {
            if p.0 == name {
                return Some(&p.1);
            }
        }
        self.path.as_deref()
    }

    /// The planner's options for this model (upstream config.zig:60
    /// options).
    pub fn options(&self) -> plan::Options {
        let mut o = plan::Options {
            mode: self.mode,
            layout: self.layout,
            streams: self.streams,
            context: self.context,
            rows: self.rows,
            vision: self.vision,
            margin: self.margin,
            mla: self.mla.unwrap_or(plan::MlaSplit::Heads),
            ..plan::Options::default()
        };
        if self.chunk > 0 {
            o.chunk = self.chunk;
        }
        match &self.drafter {
            Some(d) => {
                o.drafter_bytes = d.bytes;
                o.drafter_head = d.head;
            }
            None => o.drafter_head = false,
        }
        o
    }
}

/// The config (upstream config.zig:71 Config).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Config {
    pub name: String,
    pub ssh: Ssh,
    pub nodes: Vec<Node>,
    /// The MCDMA links of the data plane, each declared once; none for fake
    /// hosts and planning.
    pub links: Vec<Link>,
    pub models: Vec<Model>,
}

impl Config {
    pub fn find(&self, name: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n.name == name)
    }

    /// The link between nodes `a` and `b`, if one is declared (upstream
    /// config.zig:131 linkBetween).
    pub fn link_between(&self, a: &str, b: &str) -> Option<&Link> {
        self.links.iter().find(|l| l.joins(a, b))
    }

    pub fn model(&self, id: &str) -> Option<&Model> {
        self.models.iter().find(|m| m.id == id)
    }
}

/// Every problem found, each as "path: message", so `cluster check` can
/// print them all at once (upstream config.zig:89 Problems).
#[derive(Default)]
pub struct Problems {
    pub list: Vec<String>,
}

impl Problems {
    pub fn add(&mut self, msg: String) {
        self.list.push(msg);
    }

    pub fn ok(&self) -> bool {
        self.list.is_empty()
    }
}

/// The parse's failure (any problem rode out in `probs`) (upstream's
/// error.Invalid).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    Invalid,
}

/// Parse and validate; on any problem returns Invalid with every problem
/// in `probs` (upstream config.zig:104 parse).
pub fn parse(text: &str, probs: &mut Problems) -> Result<Config, ConfigError> {
    let root: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(e) => {
            probs.add(format!("cluster.json: not JSON ({e})"));
            return Err(ConfigError::Invalid);
        }
    };
    if !root.is_object() {
        probs.add("cluster.json: the top level must be an object".to_string());
        return Err(ConfigError::Invalid);
    }
    let o = root.as_object().expect("the object");
    if str_field(o.get("schema")).unwrap_or("") != SCHEMA {
        probs.add(format!("schema: must be \"{SCHEMA}\""));
    }
    let transport = str_field(o.get("transport")).unwrap_or("mcdma");
    if transport != "mcdma" {
        probs.add(format!(
            "transport: \"{transport}\" is not supported; the data plane is MCDMA direct memory access only (no TCP)"
        ));
    }
    let mut c = Config {
        name: str_field(o.get("cluster")).unwrap_or("").to_string(),
        ..Config::default()
    };
    if c.name.is_empty() {
        probs.add("cluster: a name is required".to_string());
    }
    if let Some(s) = o.get("ssh").filter(|s| s.is_object()) {
        let so = s.as_object().expect("the ssh object");
        c.ssh = Ssh {
            user: str_field(so.get("user")).map(|s| s.to_string()),
            key: str_field(so.get("key")).map(|s| s.to_string()),
        };
    }
    c.nodes = parse_nodes(o.get("nodes"), probs);
    c.links = parse_links(o.get("links"), probs);
    c.models = parse_models(o.get("models"), probs);
    let every: Vec<String> = c.nodes.iter().map(|n| n.name.clone()).collect();
    for m in &mut c.models {
        if m.nodes.is_empty() {
            m.nodes = every.clone();
        }
    }
    validate(&c, probs);
    if !probs.ok() {
        return Err(ConfigError::Invalid);
    }
    Ok(c)
}

fn str_field(v: Option<&Value>) -> Option<&str> {
    v.and_then(|x| x.as_str())
}

fn num_field(v: Option<&Value>) -> Option<f64> {
    v.and_then(|x| {
        x.as_f64()
    })
}

fn parse_nodes(v: Option<&Value>, probs: &mut Problems) -> Vec<Node> {
    let Some(arr) = v else {
        probs.add("nodes: at least one node is required".to_string());
        return Vec::new();
    };
    let Some(arr) = arr.as_array() else {
        probs.add("nodes: must be an array".to_string());
        return Vec::new();
    };
    let mut out: Vec<Node> = Vec::new();
    for (i, item) in arr.iter().enumerate() {
        let Some(x) = item.as_object() else {
            probs.add(format!("nodes[{i}]: must be an object"));
            continue;
        };
        let name = str_field(x.get("name")).unwrap_or("");
        let backend_text = str_field(x.get("backend")).unwrap_or("");
        let backend = if backend_text == "metal" {
            Some(node::Backend::Metal)
        } else if backend_text == "cuda" {
            Some(node::Backend::Cuda)
        } else {
            None
        };
        if backend.is_none() {
            probs.add(format!(
                "nodes[{i}] ({name}): backend must be \"metal\" or \"cuda\""
            ));
        }
        let mut n = Node {
            name: name.to_string(),
            address: str_field(x.get("address")).unwrap_or("").to_string(),
            via: str_field(x.get("via")).map(|s| s.to_string()),
            backend: backend.unwrap_or(node::Backend::Metal),
            chip: str_field(x.get("chip"))
                .or_else(|| str_field(x.get("gpu")))
                .map(|s| s.to_string()),
            root: str_field(x.get("model_root")).map(|s| s.to_string()),
            ..Node::default()
        };
        if let Some(l) = x.get("library") {
            n.library = Some(str_field(Some(l)).unwrap_or("").to_string());
        }
        if let Some(b) = x.get("bin") {
            n.bin = Some(str_field(Some(b)).unwrap_or("").to_string());
        }
        if let Some(g) = num_field(x.get("memory_gb")) {
            n.memory = Some((g * node::GIB as f64) as u64);
        }
        if let Some(g) = num_field(x.get("gpu_limit_gb")) {
            n.gpu_limit = Some((g * node::GIB as f64) as u64);
        }
        if let Some(p) = x.get("ports") {
            if let Some(s) = p.as_str() {
                if s != "auto" {
                    probs.add(format!("nodes[{i}] ({name}).ports: \"auto\" or a list"));
                }
            } else if let Some(list) = p.as_array() {
                let mut ports: Vec<Port> = Vec::new();
                for pi in list {
                    let Some(po) = pi.as_object() else {
                        continue;
                    };
                    ports.push(Port {
                        device: str_field(po.get("device")).unwrap_or("").to_string(),
                        peer: str_field(po.get("peer")).unwrap_or("").to_string(),
                        gbps: num_field(po.get("gbps")).unwrap_or(0.0) as u32,
                    });
                }
                n.ports = Some(ports);
            } else {
                probs.add(format!("nodes[{i}] ({name}).ports: \"auto\" or a list"));
            }
        }
        out.push(n);
    }
    out
}

fn parse_links(v: Option<&Value>, probs: &mut Problems) -> Vec<Link> {
    let Some(arr) = v else {
        return Vec::new();
    };
    let Some(arr) = arr.as_array() else {
        probs.add("links: must be an array, one entry per MCDMA link".to_string());
        return Vec::new();
    };
    let mut out: Vec<Link> = Vec::new();
    for (i, item) in arr.iter().enumerate() {
        let Some(x) = item.as_object() else {
            probs.add(format!("links[{i}]: must be an object"));
            continue;
        };
        let name = str_field(x.get("name")).unwrap_or("").to_string();
        let mut l = Link {
            name: name.clone(),
            kind: None,
            mtu: 4096,
            ends: [End::default(), End::default()],
        };
        if let Some(k) = x.get("kind") {
            let kind = str_field(Some(k)).and_then(|s| match s {
                "tb5" => Some(LinkKind::Tb5),
                "cx5" => Some(LinkKind::Cx5),
                _ => None,
            });
            if matches!(kind, Some(LinkKind::Tb5) | Some(LinkKind::Cx5)) {
                l.kind = kind;
            } else {
                probs.add(format!("links[{i}] ({name}).kind: \"tb5\" or \"cx5\""));
            }
        }
        if let Some(m) = x.get("mtu") {
            l.mtu = m
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .unwrap_or_default();
        }
        let ends = x.get("ends");
        let good = ends
            .and_then(|e| e.as_array())
            .filter(|a| a.len() == 2 && a[0].is_object() && a[1].is_object());
        let Some(ends) = good else {
            probs.add(format!(
                "links[{i}] ({name}).ends: two objects, one per node the link joins"
            ));
            continue;
        };
        let mut whole = true;
        for (k, ev) in ends.iter().enumerate() {
            let y = ev.as_object().expect("the ends object");
            let mut e = End {
                node: str_field(y.get("node")).unwrap_or("").to_string(),
                device: str_field(y.get("device")).unwrap_or("").to_string(),
                via: str_field(y.get("via")).unwrap_or("").to_string(),
                port: 0,
                gid: None,
            };
            if let Some(p) = y.get("port") {
                match p.as_i64() {
                    Some(v) if (1..=65535).contains(&v) => e.port = v as u16,
                    _ => {
                        probs.add(format!(
                            "links[{i}] ({name}).ends[{k}].port: an exchange port from 1 to 65535"
                        ));
                        whole = false;
                    }
                }
            }
            if let Some(g) = y.get("gid") {
                match g.as_i64() {
                    Some(v) if (-1..=255).contains(&v) => e.gid = Some(v as i32),
                    _ => {
                        probs.add(format!(
                            "links[{i}] ({name}).ends[{k}].gid: a GID index from 0 to 255, or -1 to scan (Thunderbolt only)"
                        ));
                        whole = false;
                    }
                }
            }
            l.ends[k] = e;
        }
        if whole {
            out.push(l);
        }
    }
    out
}

fn parse_names(v: Option<&Value>) -> Vec<String> {
    let Some(arr) = v.and_then(|a| a.as_array()) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|x| x.as_str().map(|s| s.to_string()))
        .collect()
}

fn degree(v: Option<&Value>, path: &str, probs: &mut Problems) -> u32 {
    let Some(x) = v else {
        return 0;
    };
    if let Some(s) = x.as_str() {
        if s == "auto" {
            return 0;
        }
    }
    if let Some(i) = x.as_i64() {
        if (1..=256).contains(&i) {
            return i as u32;
        }
    }
    probs.add(format!("{path}: a degree from 1 to 256, or \"auto\""));
    0
}

fn parse_models(v: Option<&Value>, probs: &mut Problems) -> Vec<Model> {
    let Some(v) = v else {
        return Vec::new();
    };
    let Some(obj) = v.as_object() else {
        probs.add("models: must be an object keyed by model id".to_string());
        return Vec::new();
    };
    let mut out: Vec<Model> = Vec::new();
    for (id, x) in obj {
        let Some(o) = x.as_object() else {
            probs.add(format!("models.{id}: must be an object"));
            continue;
        };
        let mut m = Model {
            id: id.clone(),
            nodes: parse_names(o.get("nodes")),
            prefill: parse_names(o.get("prefill")),
            decode: parse_names(o.get("decode")),
            ..Model::for_id(id)
        };
        if let Some(p) = o.get("path") {
            if let Some(s) = p.as_str() {
                m.path = Some(s.to_string());
            } else if let Some(per) = p.as_object() {
                for (k, v) in per {
                    if let Some(s) = v.as_str() {
                        m.paths.push((k.clone(), s.to_string()));
                    }
                }
            } else {
                probs.add(format!(
                    "models.{id}.path: a path, or an object of node name to path"
                ));
            }
        } else {
            probs.add(format!("models.{id}.path: required"));
        }
        if let Some(p) = o.get("parallel").filter(|p| p.is_object()) {
            let po = p.as_object().expect("the parallel object");
            m.layout = plan::Layout {
                tensor: degree(
                    po.get("tensor"),
                    &format!("models.{id}.parallel.tensor"),
                    probs,
                ),
                pipeline: degree(
                    po.get("pipeline"),
                    &format!("models.{id}.parallel.pipeline"),
                    probs,
                ),
                expert: degree(
                    po.get("expert"),
                    &format!("models.{id}.parallel.expert"),
                    probs,
                ),
            };
        }
        let mode = str_field(o.get("mode")).unwrap_or("converged");
        if mode == "disaggregated" {
            m.mode = plan::Mode::Disaggregated;
        } else if mode != "converged" {
            probs.add(format!(
                "models.{id}.mode: \"converged\" or \"disaggregated\""
            ));
        }
        if let Some(d) = o.get("drafter").filter(|d| d.is_object()) {
            let dobj = d.as_object().expect("the drafter object");
            m.drafter = Some(Drafter {
                path: str_field(dobj.get("path")).unwrap_or("").to_string(),
                bytes: (num_field(dobj.get("size_gb")).unwrap_or(0.0)
                    * node::GIB as f64) as u64,
                head: dobj
                    .get("uses_target_head")
                    .map(|h| h.as_bool().unwrap_or(true))
                    .unwrap_or(true),
            });
        }
        if let Some(n) = num_field(o.get("context")) {
            m.context = n as u64;
        }
        if let Some(n) = num_field(o.get("streams")) {
            m.streams = n as u32;
        }
        if let Some(n) = num_field(o.get("rows")) {
            m.rows = n as u32;
        }
        if let Some(n) = num_field(o.get("chunk")) {
            m.chunk = n as u32;
        }
        if let Some(split) = str_field(o.get("mla")) {
            if split == "heads" {
                m.mla = Some(plan::MlaSplit::Heads);
            } else if split == "streams" {
                m.mla = Some(plan::MlaSplit::Streams);
            } else if split != "auto" {
                probs.add(format!(
                    "models.{id}.mla: \"heads\", \"streams\" or \"auto\""
                ));
            }
        }
        if let Some(b) = o.get("vision") {
            match b.as_bool() {
                Some(on) => m.vision = on,
                None => probs.add(format!("models.{id}.vision: true or false")),
            }
        }
        if let Some(mem) = o.get("memory").filter(|m| m.is_object()) {
            if let Some(g) = num_field(mem.get("margin_gb")) {
                m.margin = (g * node::GIB as f64) as u64;
            }
        }
        out.push(m);
    }
    out
}

impl Model {
    fn for_id(id: &str) -> Model {
        Model {
            id: id.to_string(),
            ..Model::default()
        }
    }
}

impl Default for Model {
    /// Upstream's field defaults (context 131072, margin 4 GiB, the
    /// drafter's head true through the parse's default).
    fn default() -> Model {
        Model {
            id: String::new(),
            path: None,
            paths: Vec::new(),
            nodes: Vec::new(),
            layout: plan::Layout::default(),
            mode: plan::Mode::Converged,
            prefill: Vec::new(),
            decode: Vec::new(),
            drafter: None,
            context: 131072,
            streams: 1,
            rows: 16,
            chunk: 0,
            mla: None,
            vision: false,
            margin: 4 * node::GIB,
        }
    }
}

/// Names, links, layouts and backend mixes that cannot work, each with
/// what to change (upstream config.zig:250 validate).
pub fn validate(c: &Config, probs: &mut Problems) {
    for (i, n) in c.nodes.iter().enumerate() {
        if !valid_name(&n.name) {
            probs.add(format!(
                "nodes[{i}].name: 1-20 characters of [A-Za-z0-9_-] (it names the node's MCDMA links)"
            ));
        }
        if n.address.is_empty() {
            probs.add(format!(
                "nodes[{i}] ({}).address: required for the launch step",
                n.name
            ));
        }
        if c.nodes[..i].iter().any(|m| m.name == n.name) {
            probs.add(format!(
                "nodes[{i}].name: \"{}\" is used twice",
                n.name
            ));
        }
        if let Some(via) = &n.via {
            if via == &n.name {
                probs.add(format!(
                    "nodes[{i}] ({}).via: a node cannot be reached through itself",
                    n.name
                ));
            }
            if let Some(j) = c.find(via) {
                if c.nodes[j].via.is_some() {
                    probs.add(format!(
                        "nodes[{i}] ({}).via: {via} is itself reached through another node; use one hop",
                        n.name
                    ));
                }
            } else {
                probs.add(format!(
                    "nodes[{i}] ({}).via: no node is named \"{via}\"",
                    n.name
                ));
            }
        }
        if let Some(ports) = &n.ports {
            for p in ports {
                if c.find(&p.peer).is_none() {
                    probs.add(format!(
                        "nodes[{i}] ({}).ports: {} reaches \"{}\", which is not a node",
                        n.name, p.device, p.peer
                    ));
                }
            }
        }
        if let Some(lib) = &n.library {
            if !std::path::Path::new(lib).is_absolute() || lib.contains('\0') {
                probs.add(format!(
                    "nodes[{i}] ({}).library: libmcdma-fabric's absolute path (MCDMA's library is loaded from no other place)",
                    n.name
                ));
            }
        }
        if let Some(bin) = &n.bin {
            if !bin_ok(bin) {
                probs.add(format!(
                    "nodes[{i}] ({}).bin: the absolute path of that node's tensorfold, in [A-Za-z0-9_./+-] (it goes into the launch's remote command)",
                    n.name
                ));
            }
        }
    }
    for (i, l) in c.links.iter().enumerate() {
        check_link(c, l, i, probs);
    }
    for m in &c.models {
        check_model(c, m, probs);
    }
}

/// A link as MCDMA's endpoint checks it (upstream config.zig:394 checkLink).
fn check_link(c: &Config, l: &Link, i: usize, probs: &mut Problems) {
    let name = &l.name;
    if !valid_name(name) {
        probs.add(format!(
            "links[{i}].name: 1-20 characters of [A-Za-z0-9_-] (both ends give MCDMA this name)"
        ));
    }
    for old in &c.links[..i] {
        if old.name == *name {
            probs.add(format!("links[{i}].name: \"{name}\" is used twice"));
        }
    }
    if !mcdma::PATH_MTUS.contains(&l.mtu) {
        probs.add(format!(
            "links[{i}] ({name}).mtu: 1024, 2048 or 4096, the same on both ends and at most each port's active MTU (MCDMA runs any other value at 1024)"
        ));
    }
    if l.ends[0].node == l.ends[1].node {
        probs.add(format!(
            "links[{i}] ({name}).ends: a link joins two different nodes"
        ));
    }
    // mcdma.Endpoint takes one link per peer and one link per device
    let (a, b) = (&l.ends[0].node, &l.ends[1].node);
    if let Some(old) = c.links[..i].iter().find(|old| old.joins(a, b)) {
        probs.add(format!(
            "links[{i}] ({name}): {a} and {b} are already joined by link \"{}\"; MCDMA takes one link per pair of nodes",
            old.name
        ));
    }
    for (k, e) in l.ends.iter().enumerate() {
        let Some(at) = c.find(&e.node) else {
            probs.add(format!(
                "links[{i}] ({name}).ends[{k}].node: no node is named \"{}\"",
                e.node
            ));
            continue;
        };
        let backend = c.nodes[at].backend;
        let members = match verbs::device_parts(&e.device) {
            Ok(parts) => parts.len(),
            Err(_) => {
                probs.add(format!(
                    "links[{i}] ({name}).ends[{k}].device: an RDMA device, or up to 8 distinct Thunderbolt devices joined with \"+\""
                ));
                1
            }
        };
        if !via_ok(&e.via, members) {
            probs.add(format!(
                "links[{i}] ({name}).ends[{k}].via: the interface, a slash and the other end's address (\"en7/192.0.2.10\"), one per device or one for all"
            ));
        }
        if e.port == 0 {
            probs.add(format!(
                "links[{i}] ({name}).ends[{k}].port: required, the exchange port this end listens on"
            ));
        } else if e.port as usize + members > 65536 {
            probs.add(format!(
                "links[{i}] ({name}).ends[{k}].port: {members} devices take ports {} and up, past 65535",
                e.port
            ));
        }
        if l.kind == Some(LinkKind::Cx5) {
            if members > 1 {
                probs.add(format!(
                    "links[{i}] ({name}).ends[{k}].device: a ConnectX link takes one device, no bond"
                ));
            }
            if e.gid.is_none_or(|g| g < 0) {
                probs.add(format!(
                    "links[{i}] ({name}).ends[{k}].gid: a ConnectX link needs its RoCE v2 GID index (-1 scans Thunderbolt only)"
                ));
            } else if backend == node::Backend::Metal && e.gid != Some(0) {
                probs.add(format!(
                    "links[{i}] ({name}).ends[{k}].gid: {} on a Mac; the MCDMA kext has GID index 0 only",
                    e.gid.unwrap_or_default()
                ));
            }
        }
        if l.kind == Some(LinkKind::Tb5) && backend == node::Backend::Cuda {
            probs.add(format!(
                "links[{i}] ({name}): {} is a CUDA host; Thunderbolt links join Macs, a CUDA host takes a ConnectX link (\"kind\": \"cx5\")",
                e.node
            ));
        }
        for old in &c.links[..i] {
            if let Some(j) = old.end_of(&e.node) {
                if old.ends[j].device == e.device {
                    probs.add(format!(
                        "links[{i}] ({name}).ends[{k}].device: {}'s {} already carries link \"{}\"; one link per device",
                        e.node, e.device, old.name
                    ));
                }
            }
        }
    }
}

/// An absolute path the launch can put in its remote shell command as it is:
/// no spaces, quotes or other shell syntax (upstream config.zig:462 binOk).
fn bin_ok(path: &str) -> bool {
    if path.len() < 2 || !path.starts_with('/') {
        return false;
    }
    path.bytes()
        .all(|ch| ch.is_ascii_alphanumeric() || b"_./+-".contains(&ch))
}

/// MCDMA's via: one interface/address for every member, or one per member,
/// none empty or with spaces (upstream config.zig:469 viaOk).
fn via_ok(via: &str, members: usize) -> bool {
    if via.is_empty() {
        return false;
    }
    let mut count = 0usize;
    for part in via.split('+') {
        if part.is_empty() {
            return false;
        }
        if part.bytes().any(|ch| ch <= b' ' || ch == 127) {
            return false;
        }
        count += 1;
    }
    count == 1 || count == members
}

fn check_model(c: &Config, m: &Model, probs: &mut Problems) {
    let members = &m.nodes;
    for n in members {
        if c.find(n).is_none() {
            probs.add(format!("models.{}.nodes: \"{n}\" is not a node", m.id));
        }
    }
    for p in &m.paths {
        if c.find(&p.0).is_none() {
            probs.add(format!("models.{}.path: \"{}\" is not a node", m.id, p.0));
        }
    }
    // the nodes that load the model: a disaggregated model's prefill and
    // decode ("nodes" may default to every node)
    if m.path.is_none() && !m.paths.is_empty() {
        let loading: [&[String]; 2] = if m.mode == plan::Mode::Disaggregated {
            [&m.prefill, &m.decode]
        } else {
            [members.as_slice(), &[]]
        };
        for list in loading {
            for n in list {
                if m.path_for(n).is_none() {
                    probs.add(format!("models.{}.path: no path for node {n}", m.id));
                }
            }
        }
    }
    let n = members.len() as u32;
    let l = m.layout;
    if m.mode == plan::Mode::Disaggregated {
        if m.prefill.is_empty() || m.decode.is_empty() {
            probs.add(format!(
                "models.{}: disaggregated mode needs \"prefill\" and \"decode\" node lists",
                m.id
            ));
        }
        for p in &m.prefill {
            for d in &m.decode {
                if p == d {
                    probs.add(format!(
                        "models.{}: {p} is both a prefill and a decode node",
                        m.id
                    ));
                }
            }
            if c.find(p).is_none() {
                probs.add(format!("models.{}.prefill: \"{p}\" is not a node", m.id));
            }
        }
        for p in &m.decode {
            if c.find(p).is_none() {
                probs.add(format!("models.{}.decode: \"{p}\" is not a node", m.id));
            }
        }
        return;
    }
    if !m.prefill.is_empty() || !m.decode.is_empty() {
        probs.add(format!(
            "models.{}: prefill and decode lists need \"mode\": \"disaggregated\"",
            m.id
        ));
    }
    if l.tensor > 0 && l.pipeline > 0 && l.tensor * l.pipeline != n {
        probs.add(format!(
            "models.{}.parallel: tensor {} x pipeline {} must equal its {n} nodes",
            m.id, l.tensor, l.pipeline
        ));
    }
    if l.tensor > 0 && n % l.tensor != 0 {
        probs.add(format!(
            "models.{}.parallel.tensor: {} does not divide its {n} nodes",
            m.id, l.tensor
        ));
    }
    if l.pipeline > 0 && n % l.pipeline != 0 {
        probs.add(format!(
            "models.{}.parallel.pipeline: {} does not divide its {n} nodes",
            m.id, l.pipeline
        ));
    }
    if l.expert > 0 && l.tensor > 0 && l.tensor % l.expert != 0 {
        probs.add(format!(
            "models.{}.parallel.expert: {} must divide tensor {}",
            m.id, l.expert, l.tensor
        ));
    }
    let t = if l.tensor > 0 {
        l.tensor
    } else if l.pipeline > 0 {
        n / l.pipeline.max(1)
    } else {
        n
    };
    if t == 0 {
        return;
    }
    let mut stage = 0u32;
    while stage * t < n {
        let group = &members[(stage * t) as usize..(stage * t + t).min(n) as usize];
        for x in &group[1..] {
            let Some(a_idx) = c.find(&group[0]) else {
                continue;
            };
            let Some(b_idx) = c.find(x) else {
                continue;
            };
            if c.nodes[a_idx].backend == c.nodes[b_idx].backend {
                continue;
            }
            let a_name = if c.nodes[a_idx].backend == node::Backend::Metal {
                "metal"
            } else {
                "cuda"
            };
            let b_name = if c.nodes[b_idx].backend == node::Backend::Metal {
                "metal"
            } else {
                "cuda"
            };
            probs.add(format!(
                "models.{}: {} ({}) and {} ({}) share a tensor-parallel group; Metal and CUDA kernels give different bits, so put each backend in its own pipeline stage or use \"mode\": \"disaggregated\"",
                m.id, group[0], a_name, x, b_name
            ));
        }
        stage += 1;
    }
}

/// MCDMA's link-name rule: 1-20 characters of [A-Za-z0-9_-] (upstream
/// config.zig:304 validName).
pub fn valid_name(name: &str) -> bool {
    if !(1..=20).contains(&name.len()) {
        return false;
    }
    for ch in name.chars() {
        if !ch.is_ascii_alphanumeric() && ch != '_' && ch != '-' {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The worked example (upstream config_test.zig:10 example).
    pub const EXAMPLE: &str = r#"{
      "schema": "tensorfold-cluster/1",
      "cluster": "four-studios",
      "transport": "mcdma",
      "ssh": { "user": "tf", "key": "~/.ssh/cluster" },
      "nodes": [
        { "name": "node-a", "address": "192.0.2.10", "backend": "metal", "chip": "Apple M3 Ultra", "memory_gb": 512, "ports": "auto" },
        { "name": "node-b", "address": "node-b.local", "via": "node-a", "backend": "metal", "ports": "auto" },
        { "name": "node-c", "address": "node-c.local", "via": "node-a", "backend": "metal",
          "ports": [ { "device": "rdma_en3", "peer": "node-b", "gbps": 80 }, { "device": "rdma_en4", "peer": "node-a", "gbps": 80 } ] },
        { "name": "node-d", "address": "node-d.local", "via": "node-a", "backend": "metal" },
        { "name": "node-e", "address": "192.0.2.21", "backend": "cuda", "gpu": "GB10", "memory_gb": 128 },
        { "name": "spark2", "address": "192.0.2.22", "backend": "cuda", "gpu": "GB10", "memory_gb": 128 }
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

    /// The problems' check (upstream config_test.zig:40 check — every
    /// wanted problem must appear).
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

    #[test]
    fn the_worked_example_parses_metal_tp4_ep4_converged_auto_layouts_a_spark_prefilling_for_a_mac() {
        // upstream config_test.zig:54's test
        let mut probs = Problems::default();
        let c = parse(EXAMPLE, &mut probs).expect("the example parses");
        assert_eq!(c.nodes.len(), 6);
        assert_eq!(c.nodes[1].via.as_deref(), Some("node-a"));
        assert_eq!(c.nodes[4].backend, node::Backend::Cuda);
        assert_eq!(c.nodes[0].memory, Some(512 * node::GIB));
        assert_eq!(c.nodes[2].ports.as_ref().unwrap().len(), 2);
        let k3 = c.model("kimi-k3").unwrap();
        assert_eq!(
            k3.layout,
            plan::Layout {
                tensor: 4,
                pipeline: 1,
                expert: 4
            }
        );
        assert_eq!(k3.options().drafter_bytes, 4 * node::GIB);
        assert_eq!(k3.options().context, 262144);
        let glm = c.model("glm-5.3").unwrap();
        assert_eq!(glm.layout, plan::Layout::default());
        assert_eq!(glm.path_for("node-c"), Some("/data/glm53"));
        let q = c.model("qwen-27b").unwrap();
        assert_eq!(q.mode, plan::Mode::Disaggregated);
        assert_eq!(q.prefill[0], "node-e");
    }

    #[test]
    fn every_broken_file_names_what_to_change() {
        // upstream config_test.zig:70's test
        let head = "{\"schema\":\"tensorfold-cluster/1\",\"cluster\":\"x\",".to_string();
        check(
            &format!("{head}\"transport\":\"tcp\",\"nodes\":[{{\"name\":\"a\",\"address\":\"h\",\"backend\":\"metal\"}}]}}"),
            &["no TCP"],
        );
        check(
            &format!("{head}\"nodes\":[{{\"name\":\"a\",\"address\":\"h\",\"backend\":\"metal\"}},{{\"name\":\"a\",\"address\":\"h\",\"backend\":\"rocm\"}}]}}"),
            &["used twice", "backend must be"],
        );
        check(
            &format!("{head}\"nodes\":[{{\"name\":\"a\",\"address\":\"h\",\"backend\":\"metal\",\"via\":\"b\"}},{{\"name\":\"b\",\"address\":\"\",\"backend\":\"metal\",\"via\":\"a\"}}]}}"),
            &["use one hop", "address: required"],
        );
        check(
            &format!("{head}\"nodes\":[{{\"name\":\"bad name!\",\"address\":\"h\",\"backend\":\"metal\",\"via\":\"zz\"}}]}}"),
            &["1-20 characters", "no node is named"],
        );
        let four = "\"nodes\":[{\"name\":\"m1\",\"address\":\"h\",\"backend\":\"metal\"},{\"name\":\"m2\",\"address\":\"h\",\"backend\":\"metal\"},{\"name\":\"c1\",\"address\":\"h\",\"backend\":\"cuda\"},{\"name\":\"c2\",\"address\":\"h\",\"backend\":\"cuda\"}],".to_string();
        check(
            &format!("{head}{four}\"models\":{{\"k\":{{\"path\":\"/m\",\"nodes\":[\"m1\",\"m2\",\"c1\",\"c2\"],\"parallel\":{{\"tensor\":3}}}}}}}}"),
            &["does not divide"],
        );
        check(
            &format!("{head}{four}\"models\":{{\"k\":{{\"path\":\"/m\",\"nodes\":[\"m1\",\"m2\",\"c1\",\"c2\"],\"parallel\":{{\"tensor\":4,\"expert\":3}}}}}}}}"),
            &["must divide tensor"],
        );
        check(
            &format!("{head}{four}\"models\":{{\"k\":{{\"path\":\"/m\",\"nodes\":[\"m1\",\"c1\"]}}}}}}"),
            &["different bits"],
        );
        check(
            &format!("{head}{four}\"models\":{{\"k\":{{\"path\":\"/m\",\"nodes\":[\"m1\",\"m2\",\"c1\",\"c2\"],\"parallel\":{{\"tensor\":2,\"pipeline\":2}}}}}}}}"),
            &[],
        );
        check(
            &format!("{head}{four}\"models\":{{\"k\":{{\"path\":\"/m\",\"mode\":\"disaggregated\",\"prefill\":[\"c1\"],\"decode\":[\"c1\",\"zz\"]}}}}}}"),
            &["both a prefill and a decode", "\"zz\" is not a node"],
        );
        check(
            &format!("{head}{four}\"models\":{{\"k\":{{\"path\":\"/m\",\"mode\":\"disaggregated\"}}}}}}"),
            &["needs \"prefill\" and \"decode\""],
        );
        check(
            &format!("{head}{four}\"models\":{{\"k\":{{\"nodes\":[\"m9\"],\"parallel\":{{\"tensor\":\"many\"}}}}}}}}"),
            &["path: required", "\"m9\" is not a node", "or \"auto\""],
        );
        check("{\"cluster\":1}", &["schema: must be", "nodes: at least one"]);
        check("not json", &["not JSON"]);
    }

    #[test]
    fn a_configs_explicit_layout_plans_exactly_like_auto_on_the_four_studios() {
        // upstream config_test.zig:101's test
        let mut probs = Problems::default();
        let c = parse(EXAMPLE, &mut probs).expect("the example parses");
        let ck = crate::plan::testing::k3();
        let s = crate::model::k3();
        let nodes = crate::plan::testing::four(512 * node::GIB, [0; 4]);
        let mut auto = c.model("kimi-k3").unwrap().clone();
        let given = crate::plan::plan(&ck, &s, &nodes, auto.options()).unwrap();
        auto.layout = plan::Layout::default();
        let chosen = crate::plan::plan(&ck, &s, &nodes, auto.options()).unwrap();
        assert_eq!(given.layout, chosen.layout);
        assert_eq!(given.digest, chosen.digest);
    }
}
