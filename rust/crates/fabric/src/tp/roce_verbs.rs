//! Host-visible pieces of the RoCE verbs layer: HCA specs, port records and
//! the IPv4/RoCE-v2 GID scan over a safe probe trait.
//!
//! Port of `zig/src/fabric/tp/roce_verbs.zig` (scan/parse helpers). The
//! dlopen'd verbs wire stays with the recorded FFI walks; `PortScan` is the
//! safe fixture seam that the upstream `ScanFixture` filled through function
//! pointers.

/// The HCAs a post stripes over.
pub const MAX_HCAS: usize = 2;
pub const LINK_ETHERNET: u8 = 2;
pub const PORT_ACTIVE: u8 = 4;

/// One HCA as configured: its device name and RoCE v2 GID index (None: detected).
///
/// Upstream: `roce_verbs.zig:66  pub const HcaSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HcaSpec {
    pub name: [u8; 64],
    pub name_len: u8,
    pub gid: Option<u8>,
}

impl Default for HcaSpec {
    fn default() -> Self {
        HcaSpec {
            name: [0; 64],
            name_len: 0,
            gid: None,
        }
    }
}

impl HcaSpec {
    pub fn name_str(&self) -> &str {
        let n = (self.name_len as usize).min(self.name.len());
        std::str::from_utf8(&self.name[..n]).unwrap_or("")
    }
}

/// A device's port 1 as `roce_pick::choose` sees it: up, Ethernet, and its
/// IPv4 RoCE v2 GID (index and address).
///
/// Upstream: `roce_verbs.zig:153  pub const Port`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Port {
    pub spec: HcaSpec,
    pub active: bool,
    pub ethernet: bool,
    pub ipv4: Option<[u8; 4]>,
}

/// Parsing `TF_TP_ROCE_HCA`'s `name[:gid],name[:gid]` refusals.
///
/// Upstream: the error set of `roce_verbs.zig:107  pub fn parseSpecs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecError {
    TooManyHcas,
    BadHcaName,
    BadGid,
}

impl std::fmt::Display for SpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SpecError::TooManyHcas => "TooManyHcas",
            SpecError::BadHcaName => "BadHcaName",
            SpecError::BadGid => "BadGid",
        })
    }
}

impl std::error::Error for SpecError {}

/// Parses `name[:gid],name[:gid]` (TF_TP_ROCE_HCA).
///
/// Upstream: `roce_verbs.zig:107  pub fn parseSpecs`.
pub fn parse_specs(text: &str) -> Result<Vec<HcaSpec>, SpecError> {
    let mut out = Vec::new();
    for item in text.split(',') {
        if out.len() == MAX_HCAS {
            return Err(SpecError::TooManyHcas);
        }
        let item = item.trim_matches(' ');
        let mut parts = item.split(':');
        let name = parts.next().unwrap_or("");
        if name.is_empty() || name.len() >= 64 {
            return Err(SpecError::BadHcaName);
        }
        let mut spec = HcaSpec {
            name_len: name.len() as u8,
            ..HcaSpec::default()
        };
        spec.name[..name.len()].copy_from_slice(name.as_bytes());
        if let Some(g) = parts.next() {
            spec.gid = Some(g.parse::<u8>().map_err(|_| SpecError::BadGid)?);
        }
        out.push(spec);
    }
    Ok(out)
}

/// An IPv4-mapped GID (::ffff:a.b.c.d): the address the HCA's netdev carries.
///
/// Upstream: `roce_verbs.zig:131  pub fn ipv4Mapped`.
pub fn ipv4_mapped(g: [u8; 16]) -> bool {
    g[..10].iter().all(|&b| b == 0) && g[10] == 0xff && g[11] == 0xff
}

/// Port attributes read through the probe seam.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PortInfo {
    /// `state == PORT_ACTIVE`.
    pub active: bool,
    /// `link_layer == LINK_ETHERNET`.
    pub ethernet: bool,
    pub gid_tbl_len: i32,
}

/// Safe seam over the verbs device table and GID queries (upstream's
/// `Verbs` callback table, used by `ScanFixture` and by `scanPorts`).
pub trait PortScan {
    fn device_names(&self) -> Vec<String>;
    fn port(&self, name: &str) -> Option<PortInfo>;
    fn gid(&self, name: &str, index: u32) -> Option<[u8; 16]>;
    fn gid_type(&self, name: &str, index: u32) -> Option<u32>;
}

/// The lowest RoCE v2 GID index that is IPv4-mapped; sysfs cannot answer in
/// the safe seam, so the verbs `gid_type` (odd indices RoCE v2 in the fixture)
/// decides, defaulting to v2 when the library cannot say.
pub fn detect_gid(probe: &dyn PortScan, name: &str, table: i32) -> Option<u8> {
    let limit = (table.max(0) as u32).min(255);
    for i in 0..limit {
        let Some(g) = probe.gid(name, i) else {
            continue;
        };
        if !ipv4_mapped(g) {
            continue;
        }
        let v2 = match probe.gid_type(name, i) {
            Some(t) => t == 2,
            None => true,
        };
        if v2 {
            return Some(i as u8);
        }
    }
    None
}

/// Port 1 of every device that opens, in the device list's order, at most 8.
///
/// Upstream: `roce_verbs.zig:158  pub fn scanPorts`.
pub fn scan_ports(probe: &dyn PortScan) -> Vec<Port> {
    let mut out = Vec::new();
    for name in probe.device_names() {
        if out.len() == 8 {
            break;
        }
        let Some(info) = probe.port(&name) else {
            continue;
        };
        let mut p = Port {
            active: info.active,
            ethernet: info.ethernet,
            ..Port::default()
        };
        let n = name.len().min(63);
        p.spec.name_len = n as u8;
        p.spec.name[..n].copy_from_slice(&name.as_bytes()[..n]);
        if p.active
            && p.ethernet
            && let Some(gi) = detect_gid(probe, &name, info.gid_tbl_len)
            && let Some(g) = probe.gid(&name, gi as u32)
        {
            p.spec.gid = Some(gi);
            p.ipv4 = Some([g[12], g[13], g[14], g[15]]);
        }
        out.push(p);
    }
    out
}
