//! Which RoCE devices a rank stripes over: TF_TP_ROCE_HCA, else the usable
//! ports on an IPv4 /24 the peer also has.
//!
//! Port of `zig/src/fabric/tp/roce_pick.zig` (586 lines): the pure port
//! selection (`choose`, `choose_peers`), the port-list wire blob
//! (`encode`/`decode`), name/hca-line formatting and `TF_TP_ROCE_HCA`
//! spec parsing (from `roce_verbs.zig`). The live verbs scan, bootstrap
//! `selectFrom` socket gather and `hca` CLI walks are the OS/FFI half and
//! stay unported; the host witnesses in `roce_pick.zig:234-330` run over
//! fixture ports.

use crate::verbs::VerbsError;

/// Ports a rank lists to its peers (a DGX Spark's ConnectX-7 shows four
/// RDMA devices).
///
/// Upstream: `roce_pick.zig:12  pub const max_ports`.
pub const MAX_PORTS: usize = 8;
/// Upstream: `roce_guard.zig: max_hcas` / `roce_verbs.zig:10  pub const max_hcas`.
pub const MAX_HCAS: usize = 2;
/// Upstream: `roce_pick.zig:13  const blob_bytes`.
pub const BLOB_BYTES: usize = 1 + 4 * MAX_PORTS;
/// Upstream: `roce_pick.zig:179  pub const list_bytes`.
pub const LIST_BYTES: usize = MAX_HCAS * (64 + 4);

/// One HCA as configured: its device name and RoCE v2 GID index (None:
/// detected).
///
/// Upstream: `roce_verbs.zig:71  pub const HcaSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HcaSpec {
    pub name: [u8; 64],
    pub name_len: u8,
    pub gid: Option<u8>,
}

impl HcaSpec {
    pub fn new(name: &[u8], gid: Option<u8>) -> HcaSpec {
        let mut out = HcaSpec {
            name: [0; 64],
            name_len: 0,
            gid,
        };
        let n = name.len().min(63);
        out.name[..n].copy_from_slice(&name[..n]);
        out.name_len = n as u8;
        out
    }

    pub fn name(&self) -> &[u8] {
        &self.name[..self.name_len as usize]
    }
}

/// A device's port 1 as `choose` sees it: up, Ethernet, and its IPv4
/// RoCE v2 GID (index and address).
///
/// Upstream: `roce_verbs.zig:156  pub const Port`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Port {
    pub spec: HcaSpec,
    pub active: bool,
    pub ethernet: bool,
    pub ipv4: Option<[u8; 4]>,
}

impl Default for Port {
    fn default() -> Self {
        Port {
            spec: HcaSpec {
                name: [0; 64],
                name_len: 0,
                gid: None,
            },
            active: false,
            ethernet: false,
            ipv4: None,
        }
    }
}

/// `parseSpecs`'s refusals (upstream `roce_verbs.zig:109` `TooManyHcas`,
/// `BadHcaName`, and the integer parse error).
///
/// Upstream: `roce_verbs.zig:109  pub fn parseSpecs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecError {
    TooManyHcas,
    BadHcaName,
    InvalidGid,
}

/// Parses `name[:gid],name[:gid]` (TF_TP_ROCE_HCA).
///
/// Upstream: `roce_verbs.zig:109  pub fn parseSpecs`.
pub fn parse_specs(text: &str, out: &mut [HcaSpec; MAX_HCAS]) -> Result<usize, SpecError> {
    let mut n = 0usize;
    for item in text.split(',') {
        if n == MAX_HCAS {
            return Err(SpecError::TooManyHcas);
        }
        let item = item.trim_matches(' ');
        let mut parts = item.split(':');
        let name = parts.next().unwrap_or("");
        if name.is_empty() || name.len() >= 64 {
            return Err(SpecError::BadHcaName);
        }
        let gid = match parts.next() {
            Some(g) => Some(g.parse::<u8>().map_err(|_| SpecError::InvalidGid)?),
            None => None,
        };
        out[n] = HcaSpec::new(name.as_bytes(), gid);
        n += 1;
    }
    Ok(n)
}

/// How many devices, and how: on a /24 the peer shares (`shared`), named by
/// TF_TP_ROCE_HCA (`explicit`), or neither.
///
/// Upstream: `roce_pick.zig:16  pub const Pick`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pick {
    pub n: usize,
    pub shared: bool,
    pub explicit: bool,
    pub verbs_open_error: Option<VerbsError>,
}

impl Pick {
    fn simple(n: usize, shared: bool) -> Pick {
        Pick {
            n,
            shared,
            explicit: false,
            verbs_open_error: None,
        }
    }
}

fn usable(p: &Port) -> bool {
    p.active && p.ethernet && p.ipv4.is_some()
}

fn subnet(a: [u8; 4]) -> u32 {
    (a[0] as u32) << 16 | (a[1] as u32) << 8 | a[2] as u32
}

fn count_in(list: &[[u8; 4]], net: u32) -> usize {
    list.iter().filter(|a| subnet(**a) == net).count()
}

/// Usable ports on a /24 the peers list, by subnet, each /24 as often as
/// both sides have it; else the first usable.
///
/// Upstream: `roce_pick.zig:38  pub fn choose`.
pub fn choose(
    ports: &[Port],
    peer: &[[u8; 4]],
    out: &mut [HcaSpec; MAX_HCAS],
    limit: usize,
) -> Pick {
    let cap = limit.min(MAX_HCAS);
    let mut order: Vec<usize> = Vec::new();
    for (i, p) in ports.iter().take(MAX_PORTS).enumerate() {
        if usable(p) {
            order.push(i);
        }
    }
    let m = order.len();
    let mut n = 0usize;
    for &i in &order {
        if count_in(peer, subnet(ports[i].ipv4.unwrap())) > 0 {
            n += 1;
        }
    }
    if n == 0 {
        for (k, &i) in order.iter().take(m.min(cap)).enumerate() {
            out[k] = ports[i].spec;
        }
        return Pick::simple(m.min(cap), false);
    }
    // stable insertion sort by subnet (at most MAX_PORTS entries)
    for a in 1..m {
        let mut j = a;
        while j > 0
            && subnet(ports[order[j - 1]].ipv4.unwrap()) > subnet(ports[order[j]].ipv4.unwrap())
        {
            order.swap(j - 1, j);
            j -= 1;
        }
    }
    let mut n = 0usize;
    let mut taken: Vec<u32> = Vec::new();
    for &i in &order {
        if n == cap {
            break;
        }
        let net = subnet(ports[i].ipv4.unwrap());
        let mine = taken.iter().filter(|&&t| t == net).count();
        if mine >= count_in(peer, net) {
            continue;
        }
        taken.push(net);
        out[n] = ports[i].spec;
        n += 1;
    }
    Pick::simple(n, true)
}

fn includes(specs: &[HcaSpec], s: &HcaSpec) -> bool {
    specs.iter().any(|x| x.name() == s.name())
}

/// Three ranks or more: `choose` toward each peer alone, the most ports a
/// peer (`limit` down) whose union fits.
///
/// Upstream: `roce_pick.zig:80  pub fn choosePeers`.
pub fn choose_peers(
    ports: &[Port],
    peers: &[&[[u8; 4]]],
    out: &mut [HcaSpec; MAX_HCAS],
    limit: usize,
) -> Pick {
    let cap = limit.min(MAX_HCAS);
    let mut k = cap;
    // a switch: every peer's choice is the same ports; a switchless ring:
    // each neighbour its own
    'next: while k > 0 {
        let mut n = 0usize;
        for peer in peers {
            let mut one = [HcaSpec::new(b"", None); MAX_HCAS];
            let p = choose(ports, peer, &mut one, k);
            // a peer on no /24 of ours: the first usable ports, as `choose`
            // (the wire refuses them)
            if !p.shared {
                return choose(ports, &[], out, cap);
            }
            for s in one.iter().take(p.n) {
                if !includes(&out[..n], s) {
                    if n == cap {
                        k -= 1;
                        continue 'next;
                    }
                    out[n] = *s;
                    n += 1;
                }
            }
        }
        return Pick::simple(n, true);
    }
    Pick::simple(0, false)
}

/// `[count][count x IPv4]` of the usable ports, the blob each rank sends.
///
/// Upstream: `roce_pick.zig:106  fn encode`.
pub fn encode(ports: &[Port]) -> Vec<u8> {
    let mut out = vec![0u8; 1 + 4 * MAX_PORTS];
    let mut n = 0usize;
    for p in ports.iter().take(MAX_PORTS) {
        if usable(p) {
            out[1 + 4 * n..1 + 4 * n + 4].copy_from_slice(&p.ipv4.unwrap());
            n += 1;
        }
    }
    out[0] = n as u8;
    out.truncate(1 + 4 * n);
    out
}

/// A peer's blob into `out`; a malformed one counts as no ports.
///
/// Upstream: `roce_pick.zig:117  fn decode`.
pub fn decode(blob: &[u8], out: &mut [[u8; 4]]) -> usize {
    if blob.is_empty()
        || blob[0] as usize > MAX_PORTS
        || blob.len() != 1 + 4 * blob[0] as usize
        || out.len() < blob[0] as usize
    {
        return 0;
    }
    for k in 0..blob[0] as usize {
        out[k].copy_from_slice(&blob[1 + 4 * k..1 + 4 * k + 4]);
    }
    blob[0] as usize
}

/// Device names joined by commas, with each `:gid` when `gid`
/// (TF_TP_ROCE_HCA's form) or without (NCCL_IB_HCA's).
///
/// Upstream: `roce_pick.zig:169  pub fn joinNames` (the fixed-buffer
/// `WriteFailed` becomes an owned `String` here; `LIST_BYTES` bounds it).
pub fn join_names(specs: &[HcaSpec], gid: bool) -> String {
    let mut out = String::new();
    for (i, s) in specs.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push_str(&String::from_utf8_lossy(s.name()));
        if gid && let Some(g) = s.gid {
            out.push(':');
            out.push_str(&g.to_string());
        }
    }
    out
}

/// `hcaLine`'s refusals: the upstream HcaError set (`NoRoceDevice`,
/// `NoSharedSubnet`, plus the verbs errors).
///
/// Upstream: `roce_pick.zig:181  pub const HcaError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HcaError {
    NoRoceDevice,
    NoSharedSubnet,
    LibraryUnavailable,
    MissingSymbol,
    NoDeviceList,
    NoSuchDevice,
    VerbsFailed,
    BadDeviceList,
    NoUsableGid,
}

impl std::fmt::Display for HcaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HcaError::NoRoceDevice => "NoRoceDevice",
            HcaError::NoSharedSubnet => "NoSharedSubnet",
            HcaError::LibraryUnavailable => "LibraryUnavailable",
            HcaError::MissingSymbol => "MissingSymbol",
            HcaError::NoDeviceList => "NoDeviceList",
            HcaError::NoSuchDevice => "NoSuchDevice",
            HcaError::VerbsFailed => "VerbsFailed",
            HcaError::BadDeviceList => "BadDeviceList",
            HcaError::NoUsableGid => "NoUsableGid",
        })
    }
}

impl std::error::Error for HcaError {}

impl From<VerbsError> for HcaError {
    fn from(e: VerbsError) -> Self {
        match e {
            VerbsError::LibraryUnavailable => HcaError::LibraryUnavailable,
            VerbsError::MissingSymbol => HcaError::MissingSymbol,
            VerbsError::NoDeviceList => HcaError::NoDeviceList,
            VerbsError::NoSuchDevice => HcaError::NoSuchDevice,
            VerbsError::VerbsFailed => HcaError::VerbsFailed,
            VerbsError::BadDeviceList => HcaError::BadDeviceList,
            VerbsError::NoUsableGid => HcaError::NoUsableGid,
        }
    }
}

/// `tf-tp-test hca`'s line for run_hosts.sh: `NCCL_IB_HCA=` the picked
/// devices; never the first local ports alone.
///
/// Upstream: `roce_pick.zig:189  pub fn hcaLine`.
pub fn hca_line(pick: &Pick, specs: &[HcaSpec]) -> Result<String, HcaError> {
    if pick.n == 0 {
        if let Some(e) = pick.verbs_open_error {
            return Err(e.into());
        }
        return Err(HcaError::NoRoceDevice);
    }
    if !pick.shared && !pick.explicit {
        return Err(HcaError::NoSharedSubnet);
    }
    let joined = join_names(&specs[..pick.n], false);
    Ok(format!("NCCL_IB_HCA={joined}\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn port(name: &str, active: bool, ipv4: Option<[u8; 4]>) -> Port {
        Port {
            spec: HcaSpec::new(name.as_bytes(), Some(3)),
            active,
            ethernet: true,
            ipv4,
        }
    }

    fn names(specs: &[HcaSpec]) -> String {
        join_names(specs, false)
    }

    fn listed(ports: &[Port], out: &mut [[u8; 4]; MAX_PORTS]) -> Vec<[u8; 4]> {
        let blob = encode(ports);
        let n = decode(&blob, out);
        out[..n].to_vec()
    }

    // A host with two neighbours: port f0 cabled to one Spark (both
    // functions on one /24), port f1 to the other.
    fn a_ports() -> Vec<Port> {
        vec![
            port("rocep1s0f0", true, Some([203, 0, 113, 1])),
            port("rocep1s0f1", true, Some([192, 0, 2, 1])),
            port("roceP2p1s0f0", true, Some([203, 0, 113, 65])),
            port("roceP2p1s0f1", true, Some([198, 51, 100, 1])),
        ]
    }

    // Its peer for this run: only port f1 is cabled, f0 is down.
    fn b_ports() -> Vec<Port> {
        vec![
            port("rocep1s0f0", false, None),
            port("rocep1s0f1", true, Some([192, 0, 2, 2])),
            port("roceP2p1s0f0", false, None),
            port("roceP2p1s0f1", true, Some([198, 51, 100, 2])),
        ]
    }

    /// Upstream: `roce_pick.zig:234` "a two-neighbour host picks the rails
    /// its peer shares, not its first two active ports".
    #[test]
    fn a_two_neighbour_host_picks_the_rails_its_peer_shares() {
        let mut specs = [HcaSpec::new(b"", None); MAX_HCAS];
        let a_ports = a_ports();
        let b_ports = b_ports();
        // the old rule (no peer list): the first two active ports, one of
        // them cabled to the other neighbour
        let old = choose(&a_ports, &[], &mut specs, 2);
        assert!(!old.shared);
        assert_eq!(names(&specs[..old.n]), "rocep1s0f0,rocep1s0f1");
        let mut peer_buf = [[0u8; 4]; MAX_PORTS];
        let b_addrs = listed(&b_ports, &mut peer_buf);
        assert_eq!(count_in(&b_addrs, subnet([203, 0, 113, 1])), 0);
        // with the peer's addresses: the two functions of the cabled port, on each side
        let a = choose(&a_ports, &b_addrs, &mut specs, 2);
        assert!(a.shared);
        assert_eq!(names(&specs[..a.n]), "rocep1s0f1,roceP2p1s0f1");
        let mut a_buf = [[0u8; 4]; MAX_PORTS];
        let b = choose(&b_ports, &listed(&a_ports, &mut a_buf), &mut specs, 2);
        assert_eq!(b.n, 2);
        assert_eq!(names(&specs[..b.n]), "rocep1s0f1,roceP2p1s0f1");
        // one rail asked for: the lower /24 on both sides
        let one = choose(&a_ports, &b_addrs, &mut specs, 1);
        assert_eq!(names(&specs[..one.n]), "rocep1s0f1");
    }

    /// Upstream: `roce_pick.zig:256` "two rails on one /24 count once per
    /// peer port; no shared /24 keeps the list order".
    #[test]
    fn two_rails_on_one_24_count_once_per_peer_port_and_no_shared_24_keeps_list_order() {
        let mut specs = [HcaSpec::new(b"", None); MAX_HCAS];
        let a_ports = a_ports();
        let b_ports = b_ports();
        // the neighbour cabled to port f0 lists one address on that /24:
        // one rail each, equal counts
        let one = [[203u8, 0, 113, 2]];
        let p = choose(&a_ports, &one, &mut specs, 2);
        assert_eq!(p.n, 1);
        assert_eq!(names(&specs[..p.n]), "rocep1s0f0");
        let two = [[203u8, 0, 113, 2], [203, 0, 113, 66]];
        let p = choose(&a_ports, &two, &mut specs, 2);
        assert_eq!(names(&specs[..p.n]), "rocep1s0f0,roceP2p1s0f0");
        // inactive and non-Ethernet ports never count; a peer on other
        // subnets falls back to the first usable ports
        let mut mixed = b_ports.clone();
        mixed[1].ethernet = false;
        let other = [[198u8, 51, 100, 9]];
        let q = choose(&mixed, &[([203u8, 0, 113, 9])], &mut specs, 2);
        assert!(!q.shared);
        assert_eq!(names(&specs[..q.n]), "roceP2p1s0f1");
        let q = choose(&mixed, &other, &mut specs, 2);
        assert_eq!(names(&specs[..q.n]), "roceP2p1s0f1");
        // a malformed blob is no ports; the detected GID index travels with the pick
        let mut out = [[0u8; 4]; MAX_PORTS];
        assert_eq!(decode(&[2, 1, 2, 3, 4], &mut out), 0);
        assert_eq!(specs[0].gid, Some(3));
    }

    /// Upstream: `roce_pick.zig:280` "three ranks: one port toward each
    /// neighbour of a switchless ring, the same two ports to every peer of a
    /// switch".
    #[test]
    fn three_ranks_one_port_toward_each_neighbour_and_two_to_every_peer_of_a_switch() {
        let mut specs = [HcaSpec::new(b"", None); MAX_HCAS];
        // each port's two functions on two /24s numbered by the neighbour, so
        // the lowest /24s all lead to rank 1
        let ports = vec![
            port("rocep1s0f0", true, Some([10, 1, 0, 1])),
            port("rocep1s0f1", true, Some([10, 2, 0, 1])),
            port("roceP2p1s0f0", true, Some([10, 1, 1, 1])),
            port("roceP2p1s0f1", true, Some([10, 2, 1, 1])),
        ];
        let to1 = [
            [10u8, 1, 0, 2],
            [10, 1, 1, 2],
            [10, 3, 0, 1],
            [10, 3, 1, 1],
        ];
        let to2 = [
            [10u8, 2, 0, 2],
            [10, 2, 1, 2],
            [10, 3, 0, 2],
            [10, 3, 1, 2],
        ];
        // every peer's addresses at once (the two-rank rule): both functions
        // toward rank 1, none toward rank 2
        let both: Vec<[u8; 4]> = to1.iter().chain(to2.iter()).copied().collect();
        let p = choose(&ports, &both, &mut specs, 2);
        assert_eq!(names(&specs[..p.n]), "rocep1s0f0,roceP2p1s0f0");
        let ring = choose_peers(&ports, &[&to1, &to2], &mut specs, 2);
        assert!(ring.shared);
        assert_eq!(names(&specs[..ring.n]), "rocep1s0f0,rocep1s0f1");
        // one port cannot reach two neighbours: nothing picked, and the ranks take NCCL
        assert_eq!(choose_peers(&ports, &[&to1, &to2], &mut specs, 1).n, 0);
        // a switch: both peers list the same two /24s of ours, so the
        // two-rank rule's two ports
        let s1 = [[10u8, 1, 0, 3], [10, 2, 0, 3]];
        let s2 = [[10u8, 1, 0, 4], [10, 2, 0, 4]];
        let sw = choose_peers(&ports, &[&s1, &s2], &mut specs, 2);
        assert_eq!(names(&specs[..sw.n]), "rocep1s0f0,rocep1s0f1");
        let all: Vec<[u8; 4]> = s1.iter().chain(s2.iter()).copied().collect();
        let p = choose(&ports, &all, &mut specs, 2);
        assert_eq!(names(&specs[..p.n]), "rocep1s0f0,rocep1s0f1");
        // a peer on no /24 of ours: the first usable ports, not shared, as
        // `choose` without a peer
        let elsewhere = [[10u8, 9, 9, 9]];
        let far = choose_peers(&ports, &[&to1, &elsewhere], &mut specs, 2);
        assert!(!far.shared);
        assert_eq!(names(&specs[..far.n]), "rocep1s0f0,rocep1s0f1");
    }

    /// Upstream: `roce_pick.zig:314` "hca's line: the picked names for NCCL;
    /// no device or no shared /24 is refused, an explicit list is taken".
    #[test]
    fn hcas_line_picks_names_for_nccl_and_refuses_no_device_or_no_shared_24() {
        let mut specs = [HcaSpec::new(b"", None); MAX_HCAS];
        let a_ports = a_ports();
        let b_ports = b_ports();
        let mut peer_buf = [[0u8; 4]; MAX_PORTS];
        let b_addrs = listed(&b_ports, &mut peer_buf);
        let shared = choose(&a_ports, &b_addrs, &mut specs, 2);
        assert_eq!(
            hca_line(&shared, &specs).unwrap(),
            "NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1\n"
        );
        assert_eq!(
            join_names(&specs[..shared.n], true),
            "rocep1s0f1:3,roceP2p1s0f1:3"
        );
        // the old fallback (first active ports, no /24 in common) is what
        // NCCL failed on: refused, never printed
        let no_shared = choose(&a_ports, &[[10u8, 9, 9, 9]], &mut specs, 2);
        assert_eq!(hca_line(&no_shared, &specs), Err(HcaError::NoSharedSubnet));
        let none = choose(&[], &[], &mut specs, 2);
        assert_eq!(hca_line(&none, &specs), Err(HcaError::NoRoceDevice));
        let n = parse_specs("rocep1s0f1:3, roceP2p1s0f1", &mut specs).unwrap();
        let explicit = Pick {
            n,
            shared: false,
            explicit: true,
            verbs_open_error: None,
        };
        assert_eq!(
            hca_line(&explicit, &specs).unwrap(),
            "NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1\n"
        );
    }

    /// Upstream: `roce_pick.zig:486` "hca distinguishes missing verbs symbols
    /// from an empty successful scan" (the pure hca_line refusal half: a
    /// kept verbs error wins over NoRoceDevice).
    #[test]
    fn hca_line_keeps_a_verbs_load_failure_over_no_roce_device() {
        let specs = [HcaSpec::new(b"", None); MAX_HCAS];
        for (verbs, want) in [
            (VerbsError::LibraryUnavailable, HcaError::LibraryUnavailable),
            (VerbsError::MissingSymbol, HcaError::MissingSymbol),
            (VerbsError::VerbsFailed, HcaError::VerbsFailed),
        ] {
            let pick = Pick {
                n: 0,
                shared: false,
                explicit: false,
                verbs_open_error: Some(verbs),
            };
            assert_eq!(hca_line(&pick, &specs), Err(want));
        }
    }

    /// Port-added: `parse_specs` trims spaces, refuses a third HCA, an empty
    /// or overlong name and a malformed GID.
    #[test]
    fn port_added_parse_specs_guards_and_join_names() {
        let mut specs = [HcaSpec::new(b"", Some(9)); MAX_HCAS];
        let n = parse_specs("  dev0 , dev1:7", &mut specs).unwrap();
        assert_eq!(n, 2);
        assert_eq!(specs[0].name(), b"dev0");
        assert_eq!(specs[0].gid, None);
        assert_eq!(specs[1].name(), b"dev1");
        assert_eq!(specs[1].gid, Some(7));
        assert_eq!(parse_specs("a,b,c", &mut specs), Err(SpecError::TooManyHcas));
        assert_eq!(parse_specs(":3", &mut specs), Err(SpecError::BadHcaName));
        assert_eq!(parse_specs("dev:999", &mut specs), Err(SpecError::InvalidGid));
        let long = "x".repeat(64);
        assert_eq!(parse_specs(&long, &mut specs), Err(SpecError::BadHcaName));
        assert_eq!(join_names(&[], true), "");
    }
}
