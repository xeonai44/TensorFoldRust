//! Which RoCE devices a rank stripes over: TF_TP_ROCE_HCA, else the usable
//! ports on an IPv4 /24 the peer also has.
//!
//! Port of `zig/src/fabric/tp/roce_pick.zig` (586 lines). The real bootstrap
//! all-gather rides the safe `Rendezvous` trait below; the wire bootstrap and
//! its threaded tests stay with `tp::tcp`/`tp::sock`.

use super::config::Config;
use super::roce_verbs::{self as rv, Port, PortScan};
use crate::verbs::VerbsError;

/// Upstream: `roce_verbs.zig  pub const max_hcas` (the guard's ceiling).
pub const MAX_HCAS: usize = rv::MAX_HCAS;
/// Ports a rank lists to its peers (a DGX Spark's ConnectX-7 shows four RDMA devices).
///
/// Upstream: `roce_pick.zig:10  pub const max_ports`.
pub const MAX_PORTS: usize = 8;
const BLOB_BYTES: usize = 1 + 4 * MAX_PORTS;

/// How many devices, and how: on a /24 the peer shares (`shared`), named by
/// TF_TP_ROCE_HCA (`explicit`), or neither.
///
/// Upstream: `roce_pick.zig:14  pub const Pick`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pick {
    pub n: usize,
    pub shared: bool,
    pub explicit: bool,
    pub verbs_open_error: Option<VerbsError>,
}

/// The pick's refusals (`HcaError` in upstream, plus exchange/protocol errors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoceError {
    /// no active Ethernet port with an IPv4 RoCE v2 GID on this host
    NoRoceDevice,
    /// this host's ports share no IPv4 /24 with the peer's: NCCL would not reach the peer on them either
    NoSharedSubnet,
    TooLarge,
    Failed,
    BadSpec,
    Verbs(VerbsError),
}

impl std::fmt::Display for RoceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RoceError::NoRoceDevice => f.write_str("NoRoceDevice"),
            RoceError::NoSharedSubnet => f.write_str("NoSharedSubnet"),
            RoceError::TooLarge => f.write_str("TooLarge"),
            RoceError::Failed => f.write_str("Failed"),
            RoceError::BadSpec => f.write_str("BadSpec"),
            RoceError::Verbs(e) => write!(f, "{e:?}"),
        }
    }
}

impl std::error::Error for RoceError {}

/// The bootstrap all-gather seam each rank calls in the same order (upstream
/// `bootstrap.Bootstrap.allGather`).
pub trait Rendezvous {
    fn world(&self) -> u32;
    fn rank(&self) -> u32;
    /// Every rank's `mine` in rank order.
    fn all_gather(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, RoceError>;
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

fn includes(specs: &[rv::HcaSpec], s: &rv::HcaSpec) -> bool {
    specs
        .iter()
        .any(|x| x.name_str() == s.name_str())
}

/// Usable ports on a /24 the peers list, by subnet, each /24 as often as both
/// sides have it; else the first usable.
///
/// Upstream: `roce_pick.zig:36  pub fn choose`.
pub fn choose(
    ports: &[Port],
    peer: &[[u8; 4]],
    out: &mut [rv::HcaSpec; MAX_HCAS],
    limit: usize,
) -> Pick {
    let cap = limit.min(MAX_HCAS);
    let mut order = [0usize; MAX_PORTS];
    let mut m = 0usize;
    for (i, p) in ports.iter().take(MAX_PORTS).enumerate() {
        if usable(p) {
            order[m] = i;
            m += 1;
        }
    }
    let mut n = 0usize;
    for &i in &order[..m] {
        if count_in(peer, subnet(ports[i].ipv4.unwrap())) > 0 {
            n += 1;
        }
    }
    if n == 0 {
        let take = m.min(cap);
        for (k, &i) in order[..take].iter().enumerate() {
            out[k] = ports[i].spec;
        }
        return Pick {
            n: take,
            shared: false,
            explicit: false,
            verbs_open_error: None,
        };
    }
    // stable insertion sort by subnet (at most max_ports entries)
    for a in 1..m {
        let mut j = a;
        while j > 0
            && subnet(ports[order[j - 1]].ipv4.unwrap())
                > subnet(ports[order[j]].ipv4.unwrap())
        {
            order.swap(j - 1, j);
            j -= 1;
        }
    }
    let mut taken = [0u32; MAX_PORTS];
    let mut n_out = 0usize;
    for &i in &order[..m] {
        if n_out == cap {
            break;
        }
        let net = subnet(ports[i].ipv4.unwrap());
        let mine = taken[..n_out].iter().filter(|&&t| t == net).count();
        if mine >= count_in(peer, net) {
            continue;
        }
        taken[n_out] = net;
        out[n_out] = ports[i].spec;
        n_out += 1;
    }
    Pick {
        n: n_out,
        shared: true,
        explicit: false,
        verbs_open_error: None,
    }
}

/// Three ranks or more: `choose` toward each peer alone, the most ports a peer
/// (`limit` down) whose union fits.
///
/// Upstream: `roce_pick.zig:72  pub fn choosePeers`.
pub fn choose_peers(
    ports: &[Port],
    peers: &[&[[u8; 4]]],
    out: &mut [rv::HcaSpec; MAX_HCAS],
    limit: usize,
) -> Pick {
    let cap = limit.min(MAX_HCAS);
    let mut k = cap;
    'next: while k > 0 {
        let mut n = 0usize;
        for peer in peers {
            let mut one = [rv::HcaSpec::default(); MAX_HCAS];
            let p = choose(ports, peer, &mut one, k);
            // a peer on no /24 of ours: the first usable ports, as `choose` (the wire refuses them)
            if !p.shared {
                return choose(ports, &[], out, cap);
            }
            for s in &one[..p.n] {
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
        return Pick {
            n,
            shared: true,
            explicit: false,
            verbs_open_error: None,
        };
    }
    Pick {
        n: 0,
        shared: false,
        explicit: false,
        verbs_open_error: None,
    }
}

/// `[count][count x IPv4]` of the usable ports, the blob each rank sends.
fn encode(ports: &[Port], out: &mut [u8; BLOB_BYTES]) -> usize {
    let mut n = 0usize;
    for p in ports.iter().take(MAX_PORTS) {
        if usable(p) {
            out[1 + 4 * n..1 + 4 * n + 4].copy_from_slice(&p.ipv4.unwrap());
            n += 1;
        }
    }
    out[0] = n as u8;
    1 + 4 * n
}

/// A peer's blob into `out`; a malformed one counts as no ports.
fn decode(blob: &[u8], out: &mut [[u8; 4]]) -> usize {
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

/// `resolve` with how the devices were chosen, over this host's ports (a
/// collective, as `resolve`).
///
/// Upstream: `roce_pick.zig:141  pub fn select`.
pub fn select(
    cfg: &Config,
    b: &mut dyn Rendezvous,
    out: &mut [rv::HcaSpec; MAX_HCAS],
) -> Result<Pick, RoceError> {
    select_with_open(cfg, b, out, |_| Err(VerbsError::LibraryUnavailable))
}

/// `selectWithOpen`: scan ports with `open`; a library failure is kept on the
/// pick while the peer port exchange still completes.
///
/// Upstream: `roce_pick.zig:145  fn selectWithOpen`.
pub fn select_with_open<F>(
    cfg: &Config,
    b: &mut dyn Rendezvous,
    out: &mut [rv::HcaSpec; MAX_HCAS],
    open: F,
) -> Result<Pick, RoceError>
where
    F: FnOnce(Option<&str>) -> Result<Box<dyn PortScan>, VerbsError>,
{
    let mut ports: Vec<Port> = Vec::new();
    let mut open_error: Option<VerbsError> = None;
    match open(None) {
        Ok(probe) => {
            ports = rv::scan_ports(probe.as_ref());
        }
        Err(e) => open_error = Some(e),
    }
    let mut pick = select_from(cfg, b, &ports, out)?;
    pick.verbs_open_error = open_error;
    Ok(pick)
}

/// `select` over given ports (the scan's, or a test's fixture ports).
///
/// Upstream: `roce_pick.zig:164  pub fn selectFrom`.
pub fn select_from(
    cfg: &Config,
    b: &mut dyn Rendezvous,
    ports: &[Port],
    out: &mut [rv::HcaSpec; MAX_HCAS],
) -> Result<Pick, RoceError> {
    let mut mine = [0u8; BLOB_BYTES];
    let len = encode(ports, &mut mine);
    let all = b.all_gather(&mine[..len])?;
    if let Some(text) = &cfg.roce_hca {
        let specs = rv::parse_specs(text).map_err(|_| RoceError::BadSpec)?;
        let n = specs.len();
        for (i, s) in specs.into_iter().enumerate() {
            out[i] = s;
        }
        return Ok(Pick {
            n,
            shared: false,
            explicit: true,
            verbs_open_error: None,
        });
    }
    let world = b.world() as usize;
    let rank = b.rank() as usize;
    let mut peer = vec![[0u8; 4]; world * MAX_PORTS];
    let mut lists: Vec<Vec<[u8; 4]>> = Vec::new();
    let mut n_peer = 0usize;
    for (r, blob) in all.iter().enumerate() {
        if r == rank {
            continue;
        }
        let k = decode(blob, &mut peer[n_peer..]);
        lists.push(peer[n_peer..n_peer + k].to_vec());
        n_peer += k;
    }
    let pick = if b.world() >= 3 {
        let refs: Vec<&[[u8; 4]]> = lists.iter().map(|v| v.as_slice()).collect();
        choose_peers(ports, &refs, out, cfg.roce_hcas as usize)
    } else {
        choose(ports, &peer[..n_peer], out, cfg.roce_hcas as usize)
    };
    Ok(pick)
}

/// Device names joined by commas, with each `:gid` when `gid` (TF_TP_ROCE_HCA's
/// form) or without (NCCL_IB_HCA's).
///
/// Upstream: `roce_pick.zig:190  pub fn joinNames`.
pub fn join_names(specs: &[rv::HcaSpec], gid: bool) -> String {
    let mut out = String::new();
    for (i, s) in specs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(s.name_str());
        if gid && let Some(g) = s.gid {
            out.push_str(&format!(":{g}"));
        }
    }
    out
}

/// Room for `joinNames` of every device a rank stripes over.
pub const LIST_BYTES: usize = MAX_HCAS * (64 + 4);

/// `tf-tp-test hca`'s line for run_hosts.sh: `NCCL_IB_HCA=` the picked
/// devices; never the first local ports alone.
///
/// Upstream: `roce_pick.zig:219  pub fn hcaLine`.
pub fn hca_line(pick: Pick, specs: &[rv::HcaSpec]) -> Result<String, RoceError> {
    if pick.n == 0 {
        if let Some(e) = pick.verbs_open_error {
            return Err(RoceError::Verbs(e));
        }
        return Err(RoceError::NoRoceDevice);
    }
    if !pick.shared && !pick.explicit {
        return Err(RoceError::NoSharedSubnet);
    }
    Ok(format!("NCCL_IB_HCA={}\n", join_names(&specs[..pick.n], false)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tp::roce_verbs::{Port, PortInfo, PortScan};

    fn port(name: &str, active: bool, ipv4: Option<[u8; 4]>) -> Port {
        let mut p = Port {
            active,
            ethernet: true,
            ipv4,
            ..Port::default()
        };
        p.spec.name_len = name.len() as u8;
        p.spec.name[..name.len()].copy_from_slice(name.as_bytes());
        p.spec.gid = Some(3);
        p
    }

    fn names(specs: &[rv::HcaSpec]) -> String {
        join_names(specs, false)
    }

    const A_PORTS: [Port; 4] = [
        Port {
            active: true,
            ethernet: true,
            ipv4: Some([203, 0, 113, 1]),
            spec: mk("rocep1s0f0"),
        },
        Port {
            active: true,
            ethernet: true,
            ipv4: Some([192, 0, 2, 1]),
            spec: mk("rocep1s0f1"),
        },
        Port {
            active: true,
            ethernet: true,
            ipv4: Some([203, 0, 113, 65]),
            spec: mk("roceP2p1s0f0"),
        },
        Port {
            active: true,
            ethernet: true,
            ipv4: Some([198, 51, 100, 1]),
            spec: mk("roceP2p1s0f1"),
        },
    ];

    const fn mk(name: &str) -> rv::HcaSpec {
        // const helper for the fixture table (short names only)
        let bytes = name.as_bytes();
        let mut n = [0u8; 64];
        let mut i = 0;
        while i < bytes.len() {
            n[i] = bytes[i];
            i += 1;
        }
        rv::HcaSpec {
            name: n,
            name_len: bytes.len() as u8,
            gid: Some(3),
        }
    }

    const B_PORTS: [Port; 4] = [
        Port {
            active: false,
            ethernet: true,
            ipv4: None,
            spec: mk("rocep1s0f0"),
        },
        Port {
            active: true,
            ethernet: true,
            ipv4: Some([192, 0, 2, 2]),
            spec: mk("rocep1s0f1"),
        },
        Port {
            active: false,
            ethernet: true,
            ipv4: None,
            spec: mk("roceP2p1s0f0"),
        },
        Port {
            active: true,
            ethernet: true,
            ipv4: Some([198, 51, 100, 2]),
            spec: mk("roceP2p1s0f1"),
        },
    ];

    fn listed(ports: &[Port]) -> Vec<[u8; 4]> {
        let mut blob = [0u8; BLOB_BYTES];
        let n = encode(ports, &mut blob);
        let mut out = vec![[0u8; 4]; MAX_PORTS];
        let k = decode(&blob[..n], &mut out);
        out.truncate(k);
        out
    }

    /// Upstream: `roce_pick.zig:234  test "a two-neighbour host picks the rails its peer shares, not its first two active ports"`.
    #[test]
    fn a_two_neighbour_host_picks_the_rails_its_peer_shares_not_its_first_two_active_ports() {
        let mut specs = [rv::HcaSpec::default(); MAX_HCAS];
        let old = choose(&A_PORTS, &[], &mut specs, 2);
        assert!(!old.shared);
        assert_eq!("rocep1s0f0,rocep1s0f1", names(&specs[..old.n]));
        let b_addrs = listed(&B_PORTS);
        assert_eq!(0, count_in(&b_addrs, subnet([203, 0, 113, 1])));
        let a = choose(&A_PORTS, &b_addrs, &mut specs, 2);
        assert!(a.shared);
        assert_eq!("rocep1s0f1,roceP2p1s0f1", names(&specs[..a.n]));
        let a_addrs = listed(&A_PORTS);
        let b = choose(&B_PORTS, &a_addrs, &mut specs, 2);
        assert_eq!(2, b.n);
        assert_eq!("rocep1s0f1,roceP2p1s0f1", names(&specs[..b.n]));
        let one = choose(&A_PORTS, &b_addrs, &mut specs, 1);
        assert_eq!("rocep1s0f1", names(&specs[..one.n]));
    }

    /// Upstream: `roce_pick.zig:256  test "two rails on one /24 count once per peer port; no shared /24 keeps the list order"`.
    #[test]
    fn two_rails_on_one_slash24_count_once_per_peer_port_no_shared_slash24_keeps_the_list_order() {
        let mut specs = [rv::HcaSpec::default(); MAX_HCAS];
        let one = [[203, 0, 113, 2]];
        let p = choose(&A_PORTS, &one, &mut specs, 2);
        assert_eq!(1, p.n);
        assert_eq!("rocep1s0f0", names(&specs[..p.n]));
        let two = [[203, 0, 113, 2], [203, 0, 113, 66]];
        let p = choose(&A_PORTS, &two, &mut specs, 2);
        assert_eq!("rocep1s0f0,roceP2p1s0f0", names(&specs[..p.n]));
        let mut mixed = B_PORTS;
        mixed[1].ethernet = false;
        let other = [[198, 51, 100, 9]];
        let q = choose(&mixed, &[[203, 0, 113, 9]], &mut specs, 2);
        assert!(!q.shared);
        assert_eq!("roceP2p1s0f1", names(&specs[..q.n]));
        let q2 = choose(&mixed, &other, &mut specs, 2);
        assert_eq!("roceP2p1s0f1", names(&specs[..q2.n]));
        let mut out = [[0u8; 4]; MAX_PORTS];
        assert_eq!(0, decode(&[2, 1, 2, 3, 4], &mut out));
        assert_eq!(Some(3), specs[0].gid);
    }

    /// Upstream: `roce_pick.zig:280  test "three ranks: one port toward each neighbour of a switchless ring, the same two ports to every peer of a switch"`.
    #[test]
    fn three_ranks_one_port_toward_each_neighbour_of_a_switchless_ring_the_same_two_ports_to_every_peer_of_a_switch() {
        let mut specs = [rv::HcaSpec::default(); MAX_HCAS];
        let ports = [
            port("rocep1s0f0", true, Some([10, 1, 0, 1])),
            port("rocep1s0f1", true, Some([10, 2, 0, 1])),
            port("roceP2p1s0f0", true, Some([10, 1, 1, 1])),
            port("roceP2p1s0f1", true, Some([10, 2, 1, 1])),
        ];
        let to1 = [[10, 1, 0, 2], [10, 1, 1, 2], [10, 3, 0, 1], [10, 3, 1, 1]];
        let to2 = [[10, 2, 0, 2], [10, 2, 1, 2], [10, 3, 0, 2], [10, 3, 1, 2]];
        let both: Vec<[u8; 4]> = to1.iter().chain(to2.iter()).copied().collect();
        let p = choose(&ports, &both, &mut specs, 2);
        assert_eq!("rocep1s0f0,roceP2p1s0f0", names(&specs[..p.n]));
        let ring = choose_peers(&ports, &[&to1, &to2], &mut specs, 2);
        assert!(ring.shared);
        assert_eq!("rocep1s0f0,rocep1s0f1", names(&specs[..ring.n]));
        let one = choose_peers(&ports, &[&to1, &to2], &mut specs, 1);
        assert_eq!(0, one.n);
        let s1 = [[10, 1, 0, 3], [10, 2, 0, 3]];
        let s2 = [[10, 1, 0, 4], [10, 2, 0, 4]];
        let sw = choose_peers(&ports, &[&s1, &s2], &mut specs, 2);
        assert_eq!("rocep1s0f0,rocep1s0f1", names(&specs[..sw.n]));
        let all: Vec<[u8; 4]> = s1.iter().chain(s2.iter()).copied().collect();
        let p = choose(&ports, &all, &mut specs, 2);
        assert_eq!("rocep1s0f0,rocep1s0f1", names(&specs[..p.n]));
        let elsewhere = [[10, 9, 9, 9]];
        let far = choose_peers(&ports, &[&to1, &elsewhere], &mut specs, 2);
        assert!(!far.shared);
        assert_eq!("rocep1s0f0,rocep1s0f1", names(&specs[..far.n]));
    }

    /// Upstream: `roce_pick.zig:314  test "hca's line: the picked names for NCCL; no device or no shared /24 is refused, an explicit list is taken"`.
    #[test]
    fn hcas_line_the_picked_names_for_nccl_no_device_or_no_shared_slash24_is_refused_an_explicit_list_is_taken() {
        let mut specs = [rv::HcaSpec::default(); MAX_HCAS];
        let shared = choose(&A_PORTS, &listed(&B_PORTS), &mut specs, 2);
        assert_eq!(
            "NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1\n",
            hca_line(shared, &specs).unwrap()
        );
        assert_eq!(
            "rocep1s0f1:3,roceP2p1s0f1:3",
            join_names(&specs[..shared.n], true)
        );
        let no_shared = choose(&A_PORTS, &[[10, 9, 9, 9]], &mut specs, 2);
        assert_eq!(
            Err(RoceError::NoSharedSubnet),
            hca_line(no_shared, &specs)
        );
        let none = choose(&[], &[], &mut specs, 2);
        assert_eq!(Err(RoceError::NoRoceDevice), hca_line(none, &specs));
        let parsed = rv::parse_specs("rocep1s0f1:3, roceP2p1s0f1").unwrap();
        for (i, s) in parsed.iter().enumerate() {
            specs[i] = *s;
        }
        let pick = Pick {
            n: parsed.len(),
            shared: false,
            explicit: true,
            verbs_open_error: None,
        };
        assert_eq!(
            "NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1\n",
            hca_line(pick, &specs).unwrap()
        );
    }

    #[derive(Clone)]
    struct FakeDev {
        name: String,
        up: bool,
        ipv4: [u8; 4],
    }

    struct MockScan {
        host: Vec<FakeDev>,
    }

    impl PortScan for MockScan {
        fn device_names(&self) -> Vec<String> {
            self.host.iter().map(|d| d.name.clone()).collect()
        }
        fn port(&self, name: &str) -> Option<PortInfo> {
            let d = self.host.iter().find(|d| d.name == name)?;
            Some(PortInfo {
                active: d.up,
                ethernet: true,
                gid_tbl_len: 4,
            })
        }
        fn gid(&self, name: &str, index: u32) -> Option<[u8; 16]> {
            let i = self.host.iter().position(|d| d.name == name)?;
            let mut g = [0u8; 16];
            if index < 2 {
                g[0] = 0xfe;
                g[1] = 0x80;
                g[15] = (i + 1) as u8;
            } else {
                g[10] = 0xff;
                g[11] = 0xff;
                g[12..16].copy_from_slice(&self.host[i].ipv4);
            }
            Some(g)
        }
        fn gid_type(&self, _: &str, index: u32) -> Option<u32> {
            Some(if index % 2 == 1 { 2 } else { 1 })
        }
    }

    fn hosts() -> [Vec<FakeDev>; 2] {
        [
            vec![
                FakeDev {
                    name: "fx_rocep1s0f0".into(),
                    up: true,
                    ipv4: [192, 0, 2, 1],
                },
                FakeDev {
                    name: "fx_rocep1s0f1".into(),
                    up: false,
                    ipv4: [0; 4],
                },
                FakeDev {
                    name: "fx_roceP2p1s0f0".into(),
                    up: true,
                    ipv4: [198, 51, 100, 1],
                },
                FakeDev {
                    name: "fx_roceP2p1s0f1".into(),
                    up: false,
                    ipv4: [0; 4],
                },
            ],
            vec![
                FakeDev {
                    name: "fx_rocep1s0f0".into(),
                    up: false,
                    ipv4: [0; 4],
                },
                FakeDev {
                    name: "fx_rocep1s0f1".into(),
                    up: true,
                    ipv4: [192, 0, 2, 2],
                },
                FakeDev {
                    name: "fx_roceP2p1s0f0".into(),
                    up: false,
                    ipv4: [0; 4],
                },
                FakeDev {
                    name: "fx_roceP2p1s0f1".into(),
                    up: true,
                    ipv4: [198, 51, 100, 2],
                },
            ],
        ]
    }

    /// Upstream: `roce_pick.zig:414  test "the port scan reads a host's devices through verbs: state, Ethernet, the IPv4 RoCE v2 GID index"`.
    #[test]
    fn the_port_scan_reads_a_hosts_devices_through_verbs_state_ethernet_the_ipv4_roce_v2_gid_index() {
        let h = hosts();
        let scan = MockScan { host: h[0].clone() };
        let a = rv::scan_ports(&scan);
        assert_eq!(4, a.len());
        assert_eq!("fx_rocep1s0f0", a[0].spec.name_str());
        assert!(a[0].active && a[0].ethernet && !a[1].active);
        assert_eq!(Some([192, 0, 2, 1]), a[0].ipv4);
        assert_eq!(Some(3), a[0].spec.gid);
        assert_eq!(None, a[1].ipv4);
    }

    struct MockExchange {
        world: u32,
        rank: u32,
        blobs: Vec<Vec<u8>>,
    }

    impl Rendezvous for MockExchange {
        fn world(&self) -> u32 {
            self.world
        }
        fn rank(&self) -> u32 {
            self.rank
        }
        fn all_gather(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, RoceError> {
            let mut out = self.blobs.clone();
            if out.len() < self.world as usize {
                out.resize(self.world as usize, Vec::new());
            }
            if let Some(slot) = out.get_mut(self.rank as usize) {
                *slot = mine.to_vec();
            }
            Ok(out)
        }
    }

    fn encoded(ports: &[Port]) -> Vec<u8> {
        let mut blob = [0u8; BLOB_BYTES];
        let n = encode(ports, &mut blob);
        blob[..n].to_vec()
    }

    /// Upstream: `roce_pick.zig:469  test "hca keeps a verbs load failure while completing the peer's port exchange"`.
    #[test]
    fn hca_keeps_a_verbs_load_failure_while_completing_the_peers_port_exchange() {
        let h = hosts();
        let peer_scan = MockScan { host: h[1].clone() };
        let peer_ports = rv::scan_ports(&peer_scan);
        let mut specs = [rv::HcaSpec::default(); MAX_HCAS];
        for failure in [VerbsError::LibraryUnavailable, VerbsError::VerbsUnavailable] {
            let cfg0 = Config {
                world: 2,
                rank: 0,
                ..Config::default()
            };
            let mut ex0 = MockExchange {
                world: 2,
                rank: 0,
                blobs: vec![Vec::new(), encoded(&peer_ports)],
            };
            let pick0 = select_with_open(&cfg0, &mut ex0, &mut specs, |_| Err(failure)).unwrap();
            assert_eq!(Err(RoceError::Verbs(failure)), hca_line(pick0, &specs));
            let cfg1 = Config {
                world: 2,
                rank: 1,
                ..Config::default()
            };
            let mut ex1 = MockExchange {
                world: 2,
                rank: 1,
                blobs: vec![encoded(&[]), Vec::new()],
            };
            let pick1 = select_from(&cfg1, &mut ex1, &peer_ports, &mut specs).unwrap();
            assert_eq!(Err(RoceError::NoSharedSubnet), hca_line(pick1, &specs));
        }
    }

    /// Upstream: `roce_pick.zig:486  test "hca distinguishes missing verbs symbols from an empty successful scan"`.
    #[test]
    fn hca_distinguishes_missing_verbs_symbols_from_an_empty_successful_scan() {
        let cfg = Config {
            world: 1,
            rank: 0,
            ..Config::default()
        };
        let mut specs = [rv::HcaSpec::default(); MAX_HCAS];
        for failure in [VerbsError::MissingSymbol, VerbsError::VerbsUnavailable] {
            let mut ex = MockExchange {
                world: 1,
                rank: 0,
                blobs: vec![Vec::new()],
            };
            let pick = select_with_open(&cfg, &mut ex, &mut specs, |_| Err(failure)).unwrap();
            assert_eq!(Err(RoceError::Verbs(failure)), hca_line(pick, &specs));
        }
        let mut ex = MockExchange {
            world: 1,
            rank: 0,
            blobs: vec![Vec::new()],
        };
        let pick = select_from(&cfg, &mut ex, &[], &mut specs).unwrap();
        assert_eq!(Err(RoceError::NoRoceDevice), hca_line(pick, &specs));
    }

    /// Upstream: `roce_pick.zig:503  test "hca keeps an explicit list when the verbs scan cannot open its library"`.
    #[test]
    fn hca_keeps_an_explicit_list_when_the_verbs_scan_cannot_open_its_library() {
        let cfg = Config {
            world: 1,
            rank: 0,
            roce_hca: Some("fx_rocep1s0f0:3".into()),
            ..Config::default()
        };
        let mut specs = [rv::HcaSpec::default(); MAX_HCAS];
        for failure in [VerbsError::LibraryUnavailable, VerbsError::VerbsUnavailable] {
            let mut ex = MockExchange {
                world: 1,
                rank: 0,
                blobs: vec![Vec::new()],
            };
            let pick = select_with_open(&cfg, &mut ex, &mut specs, |_| Err(failure)).unwrap();
            assert_eq!(
                "NCCL_IB_HCA=fx_rocep1s0f0\n",
                hca_line(pick, &specs).unwrap()
            );
        }
    }

    // Precisely skipped live-bootstrap walks (upstream tests at roce_pick.zig:515
    // "hca over a real bootstrap: both ranks print their peer-linked ports..."
    // and roce_pick.zig:568 "three ranks over a real bootstrap: each picks one
    // port toward each neighbour of a switchless triangle"): they spawn TCP
    // threads through `bootstrap.Bootstrap.open`/`acceptOn`; the pure exchange
    // rule they exercise is covered by `choose`, `choose_peers` and
    // `MockExchange` above, and bootstrap itself waits on the `tp::tcp` seam.
}
