//! Connection admission: the open-connection slot, the per-address share
//! under pressure, the trusted proxies, and the overload reply.
//!
//! Port of `zig/src/server/http_admission.zig` (158 lines). The socket
//! operations (`nonblocking`/`reject` over a raw descriptor) are a safe gap:
//! the axum/tokio listener owns accepted sockets in this port, so only the
//! classification and response rules are host-testable here.

use std::net::{IpAddr, Ipv6Addr};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// Upstream: `http_admission.zig:5  pub const default_limit`.
pub const DEFAULT_LIMIT: u32 = 128;

/// Upstream: `http_admission.zig:6  pub const response`.
pub const RESPONSE: &str = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";

/// Upstream: `http_admission.zig:8  pub fn acquire`.
pub fn acquire(count: &AtomicU32, limit: u32) -> bool {
    let mut n = count.load(Ordering::Acquire);
    while n < limit {
        match count.compare_exchange_weak(n, n + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(actual) => n = actual,
        }
    }
    false
}

/// How long a connection with no request in progress keeps its slot once the
/// server is full.
///
/// Upstream: `http_admission.zig:18  pub const shed_after_ms`.
pub const SHED_AFTER_MS: i32 = 5_000;

/// The open-connection count from which one address's share applies
/// (96 of 128).
///
/// Upstream: `http_admission.zig:21  pub fn pressure`.
pub fn pressure(limit: u32) -> u32 {
    limit - limit / 4
}

/// One address's default share under pressure, so a single host cannot fill
/// the server.
///
/// Upstream: `http_admission.zig:26  pub fn perPeer`.
pub fn per_peer(limit: u32) -> u32 {
    (limit / 4).max(1)
}

/// `--max-connections-per-address` and `--trusted-proxy`: one address's share
/// under pressure, peers counted as local.
///
/// Upstream: `http_admission.zig:31  pub const Peering`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Peering {
    /// Slots one address may hold once `pressure` is reached; None: a quarter
    /// of the limit, 0: no share.
    pub per_address: Option<u32>,
    /// Exact addresses never counted, as loopback is not: a reverse proxy, a
    /// load balancer, Docker's bridge gateway.
    pub trusted: Vec<IpAddr>,
}

impl Peering {
    /// The share at `open` connections (this one counted) of `limit`; None
    /// below pressure or when it is off.
    ///
    /// Upstream: `http_admission.zig:38  Peering.cap`.
    #[must_use]
    pub fn cap(&self, open: u32, limit: u32) -> Option<u32> {
        let share = self.per_address.unwrap_or_else(|| per_peer(limit));
        if share == 0 || open < pressure(limit) {
            return None;
        }
        Some(share)
    }

    /// Upstream: `http_admission.zig:44  Peering.trusts`.
    #[must_use]
    pub fn trusts(&self, peer: IpAddr) -> bool {
        if peer.is_loopback() {
            return true;
        }
        let k = exact(peer);
        self.trusted.iter().any(|t| exact(*t) == k)
    }
}

/// What a connection with no request in progress asks: the open count and its
/// limit.
///
/// Upstream: `http_admission.zig:52  pub const Shed`.
#[derive(Clone, Debug)]
pub struct Shed {
    pub open: Arc<AtomicU32>,
    pub limit: u32,
}

impl Shed {
    /// Upstream: `http_admission.zig:57  Shed.due`.
    #[must_use]
    pub fn due(&self, waited_ms: i32) -> bool {
        waited_ms >= SHED_AFTER_MS && self.open.load(Ordering::Acquire) >= self.limit
    }
}

/// A peer's slot at `open` connections (this one counted), or None when its
/// address holds its share already.
///
/// Upstream: `http_admission.zig:61  pub fn admitPeer`.
pub fn admit_peer(
    peers: &Peers,
    open: u32,
    limit: u32,
    rule: &Peering,
    peer: IpAddr,
) -> Option<u16> {
    if rule.trusts(peer) {
        return Some(Peers::UNTRACKED);
    }
    peers.take(peer, rule.cap(open, limit))
}

/// The slot of a connection already counted in `open`, or None once it is
/// refused for its address's share (the open count is returned).
///
/// Upstream: `http_admission.zig:66  pub fn peerSlot`. The socket rejection
/// (`reject(fd)`) is the safe gap; the caller answers [`RESPONSE`] itself.
pub fn peer_slot(
    peers: &Peers,
    open: &AtomicU32,
    limit: u32,
    rule: &Peering,
    peer: IpAddr,
) -> Option<u16> {
    let admitted = admit_peer(peers, open.load(Ordering::Acquire), limit, rule, peer);
    if admitted.is_none() {
        open.fetch_sub(1, Ordering::AcqRel);
    }
    admitted
}

/// Gives back a connection's slot and its place in the open count.
///
/// Upstream: `http_admission.zig:74  pub fn release`.
pub fn release(peers: &Peers, open: &AtomicU32, slot: u16) {
    peers.give(slot);
    open.fetch_sub(1, Ordering::AcqRel);
}

struct PeersState {
    used: [bool; Peers::CAPACITY],
    keys: [[u8; 16]; Peers::CAPACITY],
}

impl Default for PeersState {
    fn default() -> Self {
        PeersState {
            used: [false; Peers::CAPACITY],
            keys: [[0u8; 16]; Peers::CAPACITY],
        }
    }
}

/// Open connections by remote address (IPv6 by its /64), counted at any load
/// so the share holds once pressure comes.
///
/// Upstream: `http_admission.zig:81  pub const Peers`.
pub struct Peers {
    state: Mutex<PeersState>,
}

impl Default for Peers {
    fn default() -> Self {
        Peers {
            state: Mutex::new(PeersState::default()),
        }
    }
}

impl Peers {
    /// Upstream: `http_admission.zig:82  Peers.capacity`.
    pub const CAPACITY: usize = 1024;
    /// Upstream: `http_admission.zig:83  Peers.untracked`.
    pub const UNTRACKED: u16 = Self::CAPACITY as u16;

    /// A slot for `peer`, or None when its address holds `cap` already (None
    /// `cap`: counted, never refused).
    ///
    /// Upstream: `http_admission.zig:90  Peers.take`.
    pub fn take(&self, peer: IpAddr, cap: Option<u32>) -> Option<u16> {
        let k = key(peer);
        let mut state = self.state.lock().unwrap();
        let mut held: u32 = 0;
        let mut free: Option<u16> = None;
        for i in 0..Self::CAPACITY {
            if !state.used[i] {
                if free.is_none() {
                    free = Some(i as u16);
                }
            } else if state.keys[i] == k {
                held += 1;
            }
        }
        if let Some(c) = cap {
            if held >= c {
                return None;
            }
        }
        let Some(slot) = free else {
            return Some(Self::UNTRACKED);
        };
        state.used[slot as usize] = true;
        state.keys[slot as usize] = k;
        Some(slot)
    }

    /// Upstream: `http_admission.zig:106  Peers.give`.
    pub fn give(&self, slot: u16) {
        if slot == Self::UNTRACKED {
            return;
        }
        let mut state = self.state.lock().unwrap();
        state.used[slot as usize] = false;
    }
}

/// An address as 16 bytes: an IPv4 peer in its IPv4-mapped IPv6 form, so both
/// forms of one address match.
///
/// Upstream: `http_admission.zig:121  fn exact`.
fn exact(peer: IpAddr) -> [u8; 16] {
    match peer {
        IpAddr::V4(v4) => {
            let b = v4.octets();
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, b[0], b[1], b[2], b[3]]
        }
        IpAddr::V6(v6) => v6.octets(),
    }
}

/// The counting key: IPv4 (mapped or not) by address, other IPv6 by its /64,
/// the block one subscriber is given.
///
/// Upstream: `http_admission.zig:129  pub fn key`.
#[must_use]
pub fn key(peer: IpAddr) -> [u8; 16] {
    let mut k = exact(peer);
    if matches!(peer, IpAddr::V4(_)) {
        return k;
    }
    let v6 = match peer {
        IpAddr::V6(v6) => v6,
        IpAddr::V4(_) => Ipv6Addr::UNSPECIFIED,
    };
    let mapped = matches!(v6.segments(), [0, 0, 0, 0, 0, 0xffff, _, _]);
    if !mapped {
        k[8..].fill(0);
    }
    k
}

// Safe gap: `nonblocking(fd)` and `reject(fd)` (http_admission.zig:139-158)
// write [`RESPONSE`] to a raw accepted socket. The port's listener is
// tokio/axum (`server.zig:217` → ADR-004) and owns accepted sockets safely,
// so there is no raw descriptor here to write or close; callers use
// [`RESPONSE`] as the overload reply and drop the connection.

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the slot counter acquires up to the limit and refuses past it.
    #[test]
    fn acquire_counts_up_to_the_limit() {
        let count = AtomicU32::new(0);
        assert!(acquire(&count, 2));
        assert!(acquire(&count, 2));
        assert!(!acquire(&count, 2));
        assert_eq!(count.load(Ordering::Acquire), 2);
    }

    /// Port-added: pressure is three quarters, the default share a quarter, and
    /// an explicit zero disables the share.
    #[test]
    fn pressure_and_per_peer_shares() {
        assert_eq!(pressure(128), 96);
        assert_eq!(per_peer(128), 32);
        assert_eq!(per_peer(2), 1);
        let off = Peering::default();
        assert_eq!(off.cap(95, 128), None);
        assert_eq!(off.cap(96, 128), Some(32));
        let zero = Peering {
            per_address: Some(0),
            trusted: Vec::new(),
        };
        assert_eq!(zero.cap(128, 128), None);
        let custom = Peering {
            per_address: Some(5),
            trusted: vec!["10.0.0.1".parse().unwrap()],
        };
        assert_eq!(custom.cap(128, 128), Some(5));
        assert!(custom.trusts("127.0.0.1".parse().unwrap()));
        assert!(custom.trusts("10.0.0.1".parse().unwrap()));
        assert!(!custom.trusts("10.0.0.2".parse().unwrap()));
    }

    /// Port-added: IPv4 and its IPv4-mapped IPv6 form count as one address;
    /// other IPv6 addresses count by their /64.
    #[test]
    fn keys_group_ipv4_and_ipv6_by_its_64() {
        let v4: IpAddr = "192.0.2.7".parse().unwrap();
        let mapped: IpAddr = "::ffff:192.0.2.7".parse().unwrap();
        assert_eq!(key(v4), key(mapped));
        let a: IpAddr = "2001:db8:1:2::1".parse().unwrap();
        let b: IpAddr = "2001:db8:1:2:ffff::9".parse().unwrap();
        let c: IpAddr = "2001:db8:1:3::1".parse().unwrap();
        assert_eq!(key(a), key(b));
        assert_ne!(key(a), key(c));
    }

    /// Port-added: one address's share is refused under pressure and its slots
    /// are released; trusted peers and loopback are untracked.
    #[test]
    fn peers_enforce_cap_under_pressure_and_release() {
        let peers = Peers::default();
        let rule = Peering::default();
        let peer: IpAddr = "203.0.113.5".parse().unwrap();
        for _ in 0..32 {
            assert!(admit_peer(&peers, 96, 128, &rule, peer).is_some());
        }
        assert_eq!(admit_peer(&peers, 96, 128, &rule, peer), None);
        // below pressure the share is not enforced
        assert!(admit_peer(&peers, 95, 128, &rule, peer).is_some());
        let loopback: IpAddr = "127.0.0.1".parse().unwrap();
        assert_eq!(
            admit_peer(&peers, 128, 128, &rule, loopback),
            Some(Peers::UNTRACKED)
        );
        // peer_slot returns the slot to the open count when refused
        let open = AtomicU32::new(97);
        assert_eq!(peer_slot(&peers, &open, 128, &rule, peer), None);
        assert_eq!(open.load(Ordering::Acquire), 96);
        release(&peers, &open, Peers::UNTRACKED);
        assert_eq!(open.load(Ordering::Acquire), 95);
    }

    /// Port-added: shed fires only after five seconds while full.
    #[test]
    fn shed_due_after_five_seconds_when_full() {
        let open = Arc::new(AtomicU32::new(128));
        let shed = Shed {
            open: Arc::clone(&open),
            limit: 128,
        };
        assert!(!shed.due(4_999));
        assert!(shed.due(5_000));
        open.store(127, Ordering::Release);
        assert!(!shed.due(5_000));
    }
}
