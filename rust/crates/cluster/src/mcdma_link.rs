//! A model's nodes as MCDMA ranks: ranks every node derives alike, this
//! node's links and window, its endpoint and link.
//!
//! Port of `zig/src/cluster/mcdma_link.zig` (225 lines). Everything before
//! the endpoint open is host logic over the parsed cluster file: the ranks,
//! each node's [`Spec`], the Mac kext's regions, the plan digest and the fake
//! bring-up's cables. The live [`Open`] endpoint wrapper rides the fabric's
//! MCDMA FFI and is the documented gap.

use crate::config;
use crate::fabric_link;
use crate::node;
use crate::topology;
use crate::transport;
use tensorfold_core::wyhash::Wyhash;
use tensorfold_fabric::mcdma;
use tensorfold_fabric::rdma::LinkKind;

/// The control plane's window: a step channel and one pipe per rank pair for
/// membership's hellos and beats (upstream `mcdma_link.zig:15 Sizes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub step_bytes: usize,
    pub message_bytes: usize,
    /// Each peer's staging ring (a control message is at most
    /// `message_bytes`).
    pub staging_bytes: usize,
}

impl Default for Sizes {
    fn default() -> Self {
        Sizes {
            step_bytes: 64 << 10,
            message_bytes: 64 << 10,
            staging_bytes: 1 << 20,
        }
    }
}

/// A Mac's kext registers at most 64 regions per context (port): a window,
/// each rank's 4 MiB staging pieces, the peer (`mcdma_link.zig:23`).
pub const MAC_REGIONS: usize = 64;
pub const MAC_PIECE: usize = 4 << 20;

/// The host refusals (upstream's error set; allocation errors are owned
/// collections in the port).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotARank,
    ListedTwice,
    TooManyRanks,
    TooManyLinks,
    NoLink,
    TooManyRegions,
    NoLibrary,
    /// Upstream `error.McdmaFabricUnavailable`.
    McdmaFabricUnavailable,
    /// Upstream `error.LibraryUnavailable`.
    LibraryUnavailable,
    MissingSymbol,
    WrongAbi,
    InvalidPath,
    FileNotFound,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NotARank => "NotARank",
            Error::ListedTwice => "ListedTwice",
            Error::TooManyRanks => "TooManyRanks",
            Error::TooManyLinks => "TooManyLinks",
            Error::NoLink => "NoLink",
            Error::TooManyRegions => "TooManyRegions",
            Error::NoLibrary => "NoLibrary",
            Error::McdmaFabricUnavailable => "McdmaFabricUnavailable",
            Error::LibraryUnavailable => "LibraryUnavailable",
            Error::MissingSymbol => "MissingSymbol",
            Error::WrongAbi => "WrongAbi",
            Error::InvalidPath => "InvalidPath",
            Error::FileNotFound => "FileNotFound",
        })
    }
}

impl std::error::Error for Error {}

impl From<mcdma::McdmaError> for Error {
    fn from(e: mcdma::McdmaError) -> Error {
        match e {
            mcdma::McdmaError::LibraryUnavailable => Error::LibraryUnavailable,
            mcdma::McdmaError::MissingSymbol => Error::MissingSymbol,
            mcdma::McdmaError::WrongAbi => Error::WrongAbi,
            mcdma::McdmaError::InvalidPath => Error::InvalidPath,
            _ => Error::McdmaFabricUnavailable,
        }
    }
}

/// Ranks every node derives from the file: prefill then decode as listed
/// (not "nodes"), or a converged model's nodes.
///
/// Upstream: `mcdma_link.zig:29  pub fn ranks`.
pub fn ranks(m: &config::Model) -> Vec<String> {
    if m.mode == crate::plan::Mode::Converged {
        return m.nodes.clone();
    }
    let mut out = Vec::with_capacity(m.prefill.len() + m.decode.len());
    out.extend(m.prefill.iter().cloned());
    out.extend(m.decode.iter().cloned());
    out
}

/// Upstream: `mcdma_link.zig:37  pub fn rankOf`.
pub fn rank_of(names: &[String], name: &str) -> Option<u32> {
    names
        .iter()
        .position(|n| n == name)
        .and_then(|i| u32::try_from(i).ok())
}

/// Everything this node opens, derived from the cluster file before anything
/// opens (upstream `mcdma_link.zig:43 Spec`).
#[derive(Clone, Debug)]
pub struct Spec {
    /// Node names by rank.
    pub names: Vec<String>,
    pub rank: u32,
    pub library: String,
    /// One per peer, in rank order: this node's end of each declared link.
    pub links: Vec<mcdma::Link>,
    pub layout: fabric_link::Layout,
    pub config: mcdma::Config,
}

/// Upstream: `mcdma_link.zig:54  pub const Options`.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub sizes: Sizes,
    /// Whether this host is a Mac, where a ConnectX window must fit the
    /// kext's 64 regions.
    pub mac: bool,
    pub connect_timeout_ns: u64,
    pub timeout_ns: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            sizes: Sizes::default(),
            mac: cfg!(target_os = "macos"),
            connect_timeout_ns: 300 * 1_000_000_000,
            timeout_ns: 10 * 1_000_000_000,
        }
    }
}

/// Node `name`'s ranks, links and window for model `m`; a refusal sets `why`
/// to a line naming the nodes or link.
///
/// Upstream: `mcdma_link.zig:63  pub fn spec`.
pub fn spec(
    c: &config::Config,
    m: &config::Model,
    name: &str,
    opts: Options,
    why: &mut String,
) -> Result<Spec, Error> {
    let names = ranks(m);
    let n = names.len() as u32;
    // membership addresses its links by rank, and keeps state for the first
    // transport.max_links of them
    let most = (mcdma::MAX_RANKS as u32).min(transport::MAX_LINKS as u32);
    if n > most {
        *why = format!(
            "model {} has {n} ranks; the cluster's membership over MCDMA takes at most {most}",
            m.id
        );
        return Err(Error::TooManyRanks);
    }
    for (i, x) in names.iter().enumerate() {
        if rank_of(&names[..i], x).is_some() {
            *why = format!(
                "model {}: {x} is listed twice; each node takes one rank",
                m.id
            );
            return Err(Error::ListedTwice);
        }
    }
    let Some(rank) = rank_of(&names, name) else {
        *why = format!(
            "{name} is not one of model {}'s {}",
            m.id,
            if m.mode == crate::plan::Mode::Disaggregated {
                "prefill or decode nodes"
            } else {
                "nodes"
            }
        );
        return Err(Error::NotARank);
    };
    let mut links: Vec<mcdma::Link> = Vec::with_capacity(names.len().saturating_sub(1));
    for (p, peer) in names.iter().enumerate() {
        if p == rank as usize {
            continue;
        }
        let Some(l) = c.link_between(name, peer) else {
            *why = format!(
                "no link between {name} and {peer}: declare one in \"links\"; MCDMA joins every pair of model {}'s nodes",
                m.id
            );
            return Err(Error::NoLink);
        };
        let idx = l.end_of(name).expect("the link joins this node");
        let mine = &l.ends[idx];
        let theirs = &l.ends[1 - idx];
        let mut link = mcdma::Link::new(
            p as u32,
            &mine.device,
            &mine.via,
            mine.port,
            &l.name,
        );
        link.peer_port = theirs.port;
        link.gid = mine.gid_index();
        link.mtu = l.mtu;
        link.kind = l.kind;
        links.push(link);
    }
    let s = opts.sizes;
    let layout = fabric_link::Layout::init(n, s.step_bytes, s.message_bytes);
    let window = layout.total.div_ceil(mcdma::ALIGNMENT) * mcdma::ALIGNMENT;
    if opts.mac && any_connect_x(&links) {
        let need = regions(window, s.staging_bytes, n);
        if need > MAC_REGIONS {
            *why = format!(
                "{name}'s window ({window} bytes) and {n} ranks' staging ({} bytes each) take {need} memory regions; the Mac's MCDMA kext registers at most {MAC_REGIONS} per ConnectX link (4 MiB pieces and one for the peer)",
                s.staging_bytes
            );
            return Err(Error::TooManyRegions);
        }
    }
    let node_idx = c.find(name).expect("the node exists");
    let Some(lib) = c.nodes[node_idx].library.clone() else {
        *why = format!(
            "{name} names no MCDMA library: give its node \"library\", libmcdma-fabric's absolute path"
        );
        return Err(Error::NoLibrary);
    };
    let config = mcdma::Config {
        rank,
        ranks: n,
        window_bytes: window,
        staging_bytes: s.staging_bytes,
        links: links.clone(),
        timeout_ns: opts.timeout_ns,
        connect_timeout_ns: opts.connect_timeout_ns,
    };
    Ok(Spec {
        names,
        rank,
        library: lib,
        links,
        layout,
        config,
    })
}

/// Every node of `m` as it checks itself (Metal is a Mac), so a leader
/// refuses what it would: links, library, window.
///
/// Upstream: `mcdma_link.zig:113  pub fn specAll`.
pub fn spec_all(
    c: &config::Config,
    m: &config::Model,
    sizes: Sizes,
    why: &mut String,
) -> Result<(), Error> {
    for name in ranks(m) {
        let mac = c
            .find(&name)
            .is_some_and(|i| c.nodes[i].backend == node::Backend::Metal);
        spec(
            c,
            m,
            &name,
            Options {
                sizes,
                mac,
                ..Options::default()
            },
            why,
        )?;
    }
    Ok(())
}

/// Declared links among `names` as fake-wiring cables, ports in file order:
/// probes never join a Mac to a GB10.
///
/// Upstream: `mcdma_link.zig:121  pub fn cables`.
pub fn cables(
    c: &config::Config,
    names: &[String],
) -> Result<Vec<topology::Edge>, Error> {
    let mut ports = vec![0u8; names.len()];
    let mut out = Vec::new();
    for l in &c.links {
        let Some(i) = rank_of(names, &l.ends[0].node) else {
            continue;
        };
        let Some(j) = rank_of(names, &l.ends[1].node) else {
            continue;
        };
        let (i, j) = (i as usize, j as usize);
        if ports[i] as usize == node::MAX_PORTS || ports[j] as usize == node::MAX_PORTS {
            return Err(Error::TooManyLinks);
        }
        out.push(topology::Edge {
            a: i as u16,
            a_port: ports[i],
            b: j as u16,
            b_port: ports[j],
            gbps: 0,
            kind: if l.kind == Some(LinkKind::Tb5) {
                node::LinkKind::Tb5
            } else {
                node::LinkKind::Cx5
            },
            up: true,
        });
        ports[i] += 1;
        ports[j] += 1;
    }
    Ok(out)
}

/// Regions one ConnectX context registers: the window and every rank's
/// staging in 4 MiB pieces, and one for its peer.
///
/// Upstream: `mcdma_link.zig:139  pub fn regions`.
pub fn regions(window: usize, staging: usize, n: u32) -> usize {
    let total = window.saturating_add(n as usize * staging);
    total.div_ceil(MAC_PIECE) + 1
}

/// A ConnectX link as the harness tells one on a Mac: kind cx5, or no kind
/// and the kext's rdma_mcrdma device.
fn any_connect_x(links: &[mcdma::Link]) -> bool {
    links.iter().any(|l| match l.kind {
        Some(kind) => kind == LinkKind::Cx5,
        None => l.device.starts_with("rdma_mcrdma"),
    })
}

/// The library is a file at its path (whether it is ABI 1, the endpoint
/// finds: McdmaFabricUnavailable or WrongAbi).
///
/// Upstream: `mcdma_link.zig:154  pub fn findLibrary`.
pub fn find_library(path: &str) -> std::io::Result<()> {
    std::fs::metadata(path).map(|_| ())
}

/// Whether `err` means MCDMA's library is missing or not usable (the CLI's
/// exit 3), not a link or peer failure.
///
/// Upstream: `mcdma_link.zig:159  pub fn libraryError`.
pub fn library_error(err: Error) -> bool {
    matches!(
        err,
        Error::NoLibrary
            | Error::McdmaFabricUnavailable
            | Error::LibraryUnavailable
            | Error::MissingSymbol
            | Error::WrongAbi
            | Error::InvalidPath
            | Error::FileNotFound
    )
}

fn backend_name(b: node::Backend) -> &'static str {
    match b {
        node::Backend::Metal => "metal",
        node::Backend::Cuda => "cuda",
    }
}

fn mode_name(mode: crate::plan::Mode) -> &'static str {
    match mode {
        crate::plan::Mode::Converged => "converged",
        crate::plan::Mode::Disaggregated => "disaggregated",
    }
}

fn kind_name(kind: Option<LinkKind>) -> &'static str {
    match kind {
        Some(LinkKind::Tb5) => "tb5",
        Some(LinkKind::Cx5) => "cx5",
        Some(LinkKind::Local) => "local",
        Some(LinkKind::Nccl) => "nccl",
        None => "any",
    }
}

/// The plan all nodes agree on before any round, from the file alone: the
/// model, its ranks and roles, their links.
///
/// Upstream: `mcdma_link.zig:167  pub fn planDigest`.
pub fn plan_digest(
    c: &config::Config,
    m: &config::Model,
    names: &[String],
    sizes: Sizes,
) -> u64 {
    let mut h = Wyhash::init(0x4d43_444d_4153_4b56);
    h.update(m.id.as_bytes());
    h.update(mode_name(m.mode).as_bytes());
    for v in [
        m.context,
        u64::from(m.streams),
        u64::from(m.rows),
        u64::from(m.chunk),
        u64::from(m.layout.tensor),
        u64::from(m.layout.pipeline),
        u64::from(m.layout.expert),
        names.len() as u64,
        m.prefill.len() as u64,
        sizes.step_bytes as u64,
        sizes.message_bytes as u64,
        sizes.staging_bytes as u64,
    ] {
        h.update(&v.to_le_bytes());
    }
    for x in names {
        h.update(x.as_bytes());
        h.update(b"\0");
        if let Some(i) = c.find(x) {
            h.update(backend_name(c.nodes[i].backend).as_bytes());
        }
        h.update(b"\0");
    }
    for (i, x) in names.iter().enumerate() {
        for y in &names[i + 1..] {
            let Some(l) = c.link_between(x, y) else {
                continue;
            };
            h.update(l.name.as_bytes());
            h.update(kind_name(l.kind).as_bytes());
            h.update(&l.mtu.to_le_bytes());
            // in rank order, so the digest does not depend on which end the
            // file lists first
            let first = l.end_of(x).expect("the link joins x");
            for e in [&l.ends[first], &l.ends[1 - first]] {
                for t in [&e.node, &e.device, &e.via] {
                    h.update(t.as_bytes());
                    h.update(b"\0");
                }
                let gid = e.gid_index();
                h.update(&e.port.to_le_bytes());
                h.update(&gid.to_le_bytes());
            }
        }
    }
    h.final_()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Problems};

    const MIB: usize = 1 << 20;

    /// The worked example with a node's library and one declared link
    /// (upstream config_test.zig:10 example).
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

    fn parse(text: &str) -> Result<Config, config::ConfigError> {
        let mut probs = Problems::default();
        config::parse(text, &mut probs)
    }

    fn example() -> Config {
        parse(EXAMPLE).expect("the worked example")
    }

    /// Upstream: `mcdma_link_test.zig:15`.
    #[test]
    fn a_disaggregated_models_ranks_are_its_prefill_nodes_then_its_decode_nodes_whatever_the_files_node_order()
    {
        let c = example();
        let mut m = c.model("qwen-27b").unwrap().clone();
        let names = ranks(&m);
        assert_eq!(2, names.len());
        assert_eq!("node-e", names[0]);
        assert_eq!("node-a", names[1]);
        m.prefill = vec!["p1".to_string(), "p2".to_string()];
        m.decode = vec!["d1".to_string()];
        let three = ranks(&m);
        assert_eq!("p2", three[1]);
        assert_eq!("d1", three[2]);
        assert_eq!(Some(2), rank_of(&three, "d1"));
        // a converged model keeps its node list
        let k3 = c.model("kimi-k3").unwrap();
        assert_eq!(k3.nodes, ranks(k3));
        // reversing the file's node array changes no rank
        let mut swapped = c.clone();
        swapped.nodes.reverse();
        let mut why = String::new();
        let s = spec(
            &swapped,
            c.model("qwen-27b").unwrap(),
            "node-a",
            Options {
                mac: true,
                ..Options::default()
            },
            &mut why,
        )
        .unwrap();
        assert_eq!(1, s.rank);
    }

    /// Upstream: `mcdma_link_test.zig:43`.
    #[test]
    fn each_end_derives_its_half_of_the_one_declared_link_same_name_kind_and_path_mtu_each_ends_peer_port_the_others_port()
    {
        let c = example();
        let m = c.model("qwen-27b").unwrap();
        let mut why = String::new();
        let mac = spec(
            &c,
            m,
            "node-a",
            Options {
                mac: true,
                ..Options::default()
            },
            &mut why,
        )
        .unwrap();
        let gb10 = spec(
            &c,
            m,
            "node-e",
            Options {
                mac: false,
                ..Options::default()
            },
            &mut why,
        )
        .unwrap();
        assert_eq!(1, mac.rank);
        assert_eq!(0, gb10.rank);
        assert_eq!("/opt/mcdma/libmcdma-fabric.dylib", mac.library);
        assert_eq!("/opt/mcdma/libmcdma-fabric.so", gb10.library);
        let x = &mac.links[0];
        let y = &gb10.links[0];
        assert_eq!(0, x.peer);
        assert_eq!(1, y.peer);
        assert_eq!("rdma_mcrdma0", x.device);
        assert_eq!("en7/192.0.2.31", x.via);
        assert_eq!("rocep1s0f1", y.device);
        assert_eq!(7490, x.port);
        assert_eq!(7491, x.peer_port);
        assert_eq!(x.port, y.peer_port);
        assert_eq!(y.port, x.peer_port);
        assert_eq!(0, x.gid);
        assert_eq!(1, y.gid);
        assert_eq!(x.name, y.name);
        assert_eq!(1024, x.mtu);
        assert_eq!(x.mtu, y.mtu);
        assert_eq!(Some(LinkKind::Cx5), x.kind);
        assert_eq!(x.kind, y.kind);
        // one window layout on both ends, the endpoint's alignment, the
        // layout's total
        for s in [&mac, &gb10] {
            assert_eq!(2, s.config.ranks);
            assert_eq!(s.layout.total, s.config.window_bytes);
            assert_eq!(0, s.config.window_bytes % mcdma::ALIGNMENT);
            assert_eq!(1, s.config.links.len());
        }
        assert_eq!(mac.config.window_bytes, gb10.config.window_bytes);
        assert_eq!(mac.config.staging_bytes, gb10.config.staging_bytes);
    }

    /// Upstream: `mcdma_link_test.zig:85`.
    #[test]
    fn a_node_outside_the_model_a_missing_link_a_node_listed_twice_or_no_library_is_refused_by_name_before_anything_opens()
    {
        let c = example();
        let mut m = c.model("qwen-27b").unwrap().clone();
        let mut why = String::new();
        assert_eq!(
            Err(Error::NotARank),
            spec(&c, &m, "node-b", Options::default(), &mut why).map(|_| ())
        );
        assert!(why.contains("node-b is not one of model qwen-27b's prefill or decode nodes"));
        m.decode = vec!["node-a".to_string(), "node-b".to_string()];
        assert_eq!(
            Err(Error::NoLink),
            spec(&c, &m, "node-a", Options::default(), &mut why).map(|_| ())
        );
        assert!(why.contains("no link between node-a and node-b"));
        m.decode = vec!["node-a".to_string(), "node-e".to_string()];
        assert_eq!(
            Err(Error::ListedTwice),
            spec(&c, &m, "node-a", Options::default(), &mut why).map(|_| ())
        );
        assert!(why.contains("node-e is listed twice"));
        let mut bare = c.clone();
        bare.nodes[0].library = None;
        assert_eq!(
            Err(Error::NoLibrary),
            spec(
                &bare,
                c.model("qwen-27b").unwrap(),
                "node-a",
                Options::default(),
                &mut why
            )
            .map(|_| ())
        );
        assert!(why.contains("node-a names no MCDMA library"));
        assert!(library_error(Error::NoLibrary) && !library_error(Error::NoLink));
        let many: Vec<String> = (0..17).map(|i| format!("n{i}")).collect();
        m.decode = many;
        assert_eq!(
            Err(Error::TooManyRanks),
            spec(&c, &m, "n3", Options::default(), &mut why).map(|_| ())
        );
        assert!(why.contains("18 ranks; the cluster's membership over MCDMA takes at most 16"));
    }

    /// Upstream: `mcdma_link_test.zig:113`.
    #[test]
    fn a_macs_connectx_window_past_the_kexts_64_regions_is_refused_by_name_a_linux_host_or_a_thunderbolt_link_is_not_held_to_it()
    {
        // 63 pieces of 4 MiB and the peer's region fit; one byte more does not
        assert_eq!(64, regions(63 * 4 * MIB - 2 * 16384, 16384, 2));
        assert_eq!(65, regions(63 * 4 * MIB - 2 * 16384 + 1, 16384, 2));
        let c = example();
        let m = c.model("qwen-27b").unwrap();
        let mut why = String::new();
        let small = spec(
            &c,
            m,
            "node-a",
            Options {
                mac: true,
                ..Options::default()
            },
            &mut why,
        )
        .unwrap();
        assert!(regions(small.config.window_bytes, small.config.staging_bytes, 2) <= 4);
        let big = Options {
            mac: true,
            sizes: Sizes {
                step_bytes: 64 * MIB,
                ..Sizes::default()
            },
            ..Options::default()
        };
        assert_eq!(
            Err(Error::TooManyRegions),
            spec(&c, m, "node-a", big, &mut why).map(|_| ())
        );
        assert!(why.contains("the Mac's MCDMA kext registers at most 64 per ConnectX link"));
        let linux = Options { mac: false, ..big };
        spec(&c, m, "node-e", linux, &mut why).unwrap();
        // a Thunderbolt link on a Mac registers through Apple's driver, not
        // the kext
        let mut tb = c.clone();
        tb.links[0].kind = Some(LinkKind::Tb5);
        tb.links[0].ends[0].device = "rdma_en3".to_string();
        spec(&tb, m, "node-a", big, &mut why).unwrap();
        // no kind, but the kext's device name: a ConnectX link all the same
        tb.links[0].kind = None;
        tb.links[0].ends[0].device = "rdma_mcrdma1".to_string();
        assert_eq!(
            Err(Error::TooManyRegions),
            spec(&tb, m, "node-a", big, &mut why).map(|_| ())
        );
    }

    /// Upstream: `mcdma_link_test.zig:143`.
    ///
    /// The live `Open.init` endpoint creation is FFI/device code and is not
    /// ported; the library classification and the missing file walk are.
    #[test]
    fn an_endpoint_over_a_missing_library_fails_as_mcdma_fabric_unavailable_which_counts_as_the_library_not_found()
    {
        let c = example();
        let mut why = String::new();
        let s = spec(
            &c,
            c.model("qwen-27b").unwrap(),
            "node-a",
            Options::default(),
            &mut why,
        )
        .unwrap();
        let lib = "/nonexistent/libmcdma-fabric.dylib";
        let _ = s.library;
        match find_library(lib) {
            Err(e) => assert_eq!(e.kind(), std::io::ErrorKind::NotFound),
            Ok(()) => panic!("nonexistent file must not be found"),
        }
        assert!(library_error(Error::McdmaFabricUnavailable));
    }

    /// Upstream: `mcdma_link_test.zig:157`.
    #[test]
    fn the_plan_digest_is_the_same_from_either_end_and_file_order_and_changes_with_what_both_ends_must_read_alike()
    {
        let c = example();
        let m = c.model("qwen-27b").unwrap();
        let names = ranks(m);
        let d = plan_digest(&c, m, &names, Sizes::default());
        let mut other = c.clone();
        other.nodes.reverse();
        other.links[0].ends.swap(0, 1);
        assert_eq!(d, plan_digest(&other, m, &names, Sizes::default()));
        other.links[0].mtu = 4096;
        assert_ne!(d, plan_digest(&other, m, &names, Sizes::default()));
        other.links[0].mtu = 1024;
        other.links[0].ends[0].port += 1;
        assert_ne!(d, plan_digest(&other, m, &names, Sizes::default()));
        let mut swapped = m.clone();
        swapped.prefill = m.decode.clone();
        swapped.decode = m.prefill.clone();
        assert_ne!(
            d,
            plan_digest(&c, &swapped, &ranks(&swapped), Sizes::default())
        );
        let mut longer = m.clone();
        longer.context *= 2;
        assert_ne!(d, plan_digest(&c, &longer, &names, Sizes::default()));
        assert_ne!(
            d,
            plan_digest(
                &c,
                m,
                &names,
                Sizes {
                    staging_bytes: 2 << 20,
                    ..Sizes::default()
                }
            )
        );
    }

    /// Upstream: `mcdma_link_test.zig:186`.
    #[test]
    fn every_node_of_a_model_checked_as_it_will_check_itself_a_macs_window_against_the_kexts_regions_even_from_a_cuda_leader()
    {
        let c = example();
        let m = c.model("qwen-27b").unwrap();
        let mut why = String::new();
        spec_all(&c, m, Sizes::default(), &mut why).unwrap();
        // the GB10 (CUDA) alone passes these sizes; its Mac peer (node-a)
        // does not, wherever the check runs
        let big = Sizes {
            step_bytes: 64 * MIB,
            ..Sizes::default()
        };
        spec(
            &c,
            m,
            "node-e",
            Options {
                mac: false,
                sizes: big,
                ..Options::default()
            },
            &mut why,
        )
        .unwrap();
        assert_eq!(
            Err(Error::TooManyRegions),
            spec_all(&c, m, big, &mut why)
        );
        assert!(why.starts_with("node-a's window"));
        let mut bare = c.clone();
        bare.nodes[4].library = None;
        assert_eq!(
            Err(Error::NoLibrary),
            spec_all(&bare, m, Sizes::default(), &mut why)
        );
        assert!(why.contains("node-e names no MCDMA library"));
    }

    /// Upstream: `mcdma_link_test.zig:206`.
    #[test]
    fn the_declared_links_among_a_models_ranks_are_its_fake_bringups_cables_ports_in_file_order_other_links_are_left_out()
    {
        let c = example();
        let m = c.model("qwen-27b").unwrap();
        let es = cables(&c, &ranks(m)).unwrap();
        assert_eq!(1, es.len());
        // node-a (rank 1) is the link's first end, node-e (rank 0) its second
        assert_eq!(1, es[0].a);
        assert_eq!(0, es[0].b);
        assert_eq!(0, es[0].a_port);
        assert_eq!(0, es[0].b_port);
        assert!(es[0].up && es[0].kind == node::LinkKind::Cx5);
        let k3 = c.model("kimi-k3").unwrap();
        assert_eq!(0, cables(&c, &ranks(k3)).unwrap().len());
    }
}
