//! A node's inventory (backend, the memory its GPU may hold, its RDMA
//! ports, its disk) and the cluster's totals.
//!
//! Port of `zig/src/cluster/node.zig` (159 lines). The inventory holds
//! no pointers — the fixed-size `Name` travels as bytes — and the ids
//! are stable Wyhashes of the platform UUID.

use tensorfold_core::wyhash::Wyhash;

pub type NodeId = u64;

/// 1 GiB (upstream node.zig:5 gib).
pub const GIB: u64 = 1 << 30;

/// The backends (upstream node.zig:7 Backend — metal the default).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    #[default]
    Metal = 1,
    Cuda = 2,
}

/// Thunderbolt 5 between Macs, MCDMA's ConnectX-5 between a Mac and a
/// CUDA host, ConnectX-7 between CUDA hosts (upstream node.zig:10
/// LinkKind — the inventory's kind, the fabric's rides rdma.rs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkKind {
    Tb5 = 1,
    Cx5 = 2,
    Cx7 = 3,
}

/// A GID as the verbs library reports it; on Thunderbolt GID`[0]` is the
/// bus's domain UUID (upstream node.zig:13 Gid).
pub type Gid = [u8; 16];

/// The all-zero GID (upstream node.zig:14 no_gid).
pub const NO_GID: Gid = [0; 16];

/// A short fixed-size string, so an inventory holds no pointers and
/// travels as bytes (upstream node.zig:17 Name — the zeroed default as
/// `Default`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Name {
    pub bytes: [u8; 32],
    pub len: u8,
}

impl Name {
    pub fn of(s: &str) -> Name {
        let mut n = Name::default();
        let k = s.len().min(n.bytes.len());
        n.bytes[..k].copy_from_slice(&s.as_bytes()[..k]);
        n.len = k as u8;
        n
    }

    pub fn str(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }
}

/// One RDMA port's inventory line (upstream node.zig:34 Port — the
/// defaults as `Default`: tb5, everything zeroed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Port {
    pub device: Name,
    pub kind: LinkKind,
    pub up: bool,
    pub gbps: u32,
    pub gid: Gid,
    /// The far end's GID`[0]` (zero while the port is down or the cable's
    /// peer is unknown).
    pub peer_gid: Gid,
}

impl Default for Port {
    fn default() -> Port {
        Port {
            device: Name::default(),
            kind: LinkKind::Tb5,
            up: false,
            gbps: 0,
            gid: NO_GID,
            peer_gid: NO_GID,
        }
    }
}

/// The ports one inventory holds (upstream node.zig:44 max_ports).
pub const MAX_PORTS: usize = 8;

/// A node's inventory (upstream node.zig:46 Inventory).
#[derive(Clone, Debug)]
pub struct Inventory {
    pub id: NodeId,
    pub name: Name,
    pub backend: Backend,
    pub chip: Name,
    pub gpu_cores: u32,
    /// Unified memory: the GPU's limit comes out of the same physical
    /// bytes as the host's.
    pub unified: bool,
    pub memory: u64,
    /// Bytes the GPU may keep resident: Metal's recommended working set
    /// (the wired limit) or the card's VRAM.
    pub gpu_limit: u64,
    /// iogpu.wired_limit_mb as set on a Mac; 0 means macOS chooses
    /// (gpu_limit then holds its default).
    pub wired_limit_mb: u64,
    pub free: u64,
    /// Nominal GPU memory bandwidth in bytes a second, from the chip.
    pub bandwidth: u64,
    pub disk_free: u64,
    pub port_count: u8,
    pub port_list: [Port; MAX_PORTS],
}

impl Default for Inventory {
    /// Upstream's field defaults (metal, unified, zeroed everything
    /// else).
    fn default() -> Inventory {
        Inventory {
            id: 0,
            name: Name::default(),
            backend: Backend::Metal,
            chip: Name::default(),
            gpu_cores: 0,
            unified: true,
            memory: 0,
            gpu_limit: 0,
            wired_limit_mb: 0,
            free: 0,
            bandwidth: 0,
            disk_free: 0,
            port_count: 0,
            port_list: [Port::default(); MAX_PORTS],
        }
    }
}

impl Inventory {
    pub fn ports(&self) -> &[Port] {
        &self.port_list[..self.port_count as usize]
    }

    pub fn add_port(&mut self, p: Port) {
        if self.port_count == MAX_PORTS as u8 {
            return;
        }
        self.port_list[self.port_count as usize] = p;
        self.port_count += 1;
    }

    /// The port whose own GID is `gid`, if this node has it (upstream
    /// node.zig:77 portByGid).
    pub fn port_by_gid(&self, gid: &Gid) -> Option<u8> {
        self.ports()
            .iter()
            .position(|p| &p.gid == gid)
            .map(|i| i as u8)
    }
}

/// macOS's GPU limit when iogpu.wired_limit_mb is 0: fit to 107.5 GiB on
/// 128 GiB and 222.7 GiB on 256 GiB, two thirds below that (upstream
/// node.zig:84 defaultGpuLimit — the saturating subtraction keeps the
/// small memories above the fit).
pub fn default_gpu_limit(memory: u64) -> u64 {
    let fit = (memory / 10 * 9).saturating_sub(768 * GIB / 100);
    (memory / 3 * 2).max(fit)
}

/// The GPU limit a wired-limit setting gives: the setting itself when
/// non-zero, else macOS's default (upstream node.zig:90 gpuLimitFor).
pub fn gpu_limit_for(memory: u64, wired_limit_mb: u64) -> u64 {
    if wired_limit_mb == 0 {
        default_gpu_limit(memory)
    } else {
        wired_limit_mb << 20
    }
}

/// Nominal memory bandwidth (bytes a second) for the chips we serve; 0
/// when unknown (the engine measures it) (upstream node.zig:95
/// bandwidthOf).
pub fn bandwidth_of(chip: &[u8]) -> u64 {
    const TABLE: [(&str, u64); 13] = [
        ("M3 Ultra", 819),
        ("M2 Ultra", 800),
        ("M1 Ultra", 800),
        ("M4 Max", 546),
        ("M3 Max", 400),
        ("M2 Max", 400),
        ("M1 Max", 400),
        ("M4 Pro", 273),
        ("GB10", 273),
        ("RTX PRO 6000", 1792),
        ("RTX 5090", 1792),
        ("RTX 4090", 1008),
        ("RTX 3090", 936),
    ];
    for (name, gbps) in TABLE {
        if contains(chip, name.as_bytes()) {
            return gbps * 1_000_000_000;
        }
    }
    0
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// A stable node id from a platform UUID (never zero) (upstream
/// node.zig:106 idFrom — the seed is "TFNODE").
pub fn id_from(uuid: &[u8]) -> NodeId {
    const SEED: u64 = 0x54464e4f4445;
    let h = Wyhash::hash(SEED, uuid);
    if h == 0 {
        1
    } else {
        h
    }
}

/// The cluster's totals over the inventories (upstream node.zig:111
/// Totals).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub nodes: u32,
    pub memory: u64,
    pub gpu_limit: u64,
    pub free: u64,
    pub disk_free: u64,
    pub gpu_cores: u32,
    pub bandwidth: u64,
    pub ports_up: u32,
}

/// Sum the inventories (upstream node.zig:122 totals).
pub fn totals(nodes: &[Inventory]) -> Totals {
    let mut t = Totals::default();
    for n in nodes {
        t.nodes += 1;
        t.memory += n.memory;
        t.gpu_limit += n.gpu_limit;
        t.free += n.free;
        t.disk_free += n.disk_free;
        t.gpu_cores += n.gpu_cores;
        t.bandwidth += n.bandwidth;
        for p in n.ports() {
            t.ports_up += p.up as u32;
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macos_default_gpu_limit_matches_both_measured_macs_and_two_thirds_on_small_ones() {
        // upstream node.zig:137's test
        let small = default_gpu_limit(128 * GIB) as f64;
        assert!((115_448_725_504.0 - small).abs() <= small * 1e-6);
        let big = default_gpu_limit(256 * GIB) as f64;
        assert!((239_143_780_352.0 - big).abs() <= big * 1e-6);
        assert_eq!(16 * GIB / 3 * 2, default_gpu_limit(16 * GIB));
        assert_eq!(491_520u64 << 20, gpu_limit_for(512 * GIB, 491_520));
        assert!(default_gpu_limit(512 * GIB) > 450 * GIB && default_gpu_limit(512 * GIB) < 455 * GIB);
    }

    #[test]
    fn names_ports_bandwidth_and_totals() {
        // upstream node.zig:145's test
        let mut a = Inventory {
            name: Name::of("node-a"),
            chip: Name::of("Apple M3 Ultra"),
            memory: 512 * GIB,
            gpu_limit: 400 * GIB,
            ..Inventory::default()
        };
        a.add_port(Port {
            device: Name::of("rdma_en3"),
            up: true,
            gbps: 80,
            gid: [3; 16],
            ..Port::default()
        });
        a.add_port(Port {
            device: Name::of("rdma_en2"),
            gid: [2; 16],
            ..Port::default()
        });
        let mut b = a.clone();
        b.name = Name::of("node-b");
        assert_eq!(a.name.str(), b"node-a");
        assert_eq!(a.port_by_gid(&[2; 16]), Some(1));
        assert_eq!(bandwidth_of(a.chip.str()), 819_000_000_000);
        assert_eq!(bandwidth_of(b"Apple M9"), 0);
        let t = totals(&[a, b]);
        assert_eq!(t.memory, 1024 * GIB);
        assert_eq!(t.ports_up, 2);
        assert!(id_from(b"A") != id_from(b"B") && id_from(b"A") != 0);
    }
}
