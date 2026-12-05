//! In-memory cables between in-process nodes, with cuts and crashes; no
//! sockets, one FIFO per receiving node.
//!
//! Port of `zig/src/cluster/fake_net.zig` (190 lines). Upstream's
//! ctx-pointer endpoints become the port's `Endpoint` holding the net by
//! its Arc; the messages ride the port's owned Vecs, the inbox one FIFO
//! per receiving node.

use crate::transport::{Link, LinkId, Received, Transport, TransportError};
use std::sync::{Arc, Mutex};

/// The far end of a plugged cable (upstream fake_net.zig:7 End).
#[derive(Clone, Copy, Debug)]
struct End {
    node: u8,
    port: LinkId,
}

/// One queued message (upstream fake_net.zig:9 Message — the zeroed
/// default as `Default`).
#[derive(Default)]
struct Message {
    port: LinkId,
    bytes: Vec<u8>,
}

/// The net's shared state (upstream fake_net.zig:11 Net's fields; the
/// one Mutex guards the whole net as upstream's single-threaded test
/// walk does).
struct Shared {
    /// upstream fake_net.zig:13 keeps the node count beside the ports;
    /// the walks only read the ports
    #[allow(dead_code)]
    nodes: u8,
    ports: u8,
    /// The far end of each (node, port), or None when no cable is
    /// plugged in.
    far: Vec<Option<End>>,
    cut: Vec<bool>,
    alive: Vec<bool>,
    inbox: Vec<Vec<Message>>,
    heads: Vec<usize>,
    limit_bytes: usize,
    sent: std::sync::atomic::AtomicU64,
}

/// The fake net: in-memory cables, cuts and crashes (upstream
/// fake_net.zig:11 Net).
pub struct Net {
    shared: Arc<Mutex<Shared>>,
}

/// One node's endpoint (upstream fake_net.zig:106 Endpoint — the port
/// holds the net by its Arc; the ctx pointer disappears).
#[derive(Clone)]
pub struct Endpoint {
    shared: Arc<Mutex<Shared>>,
    me: u8,
}

impl Net {
    /// `nodes` in-process nodes with `ports` ports each (upstream
    /// fake_net.zig:25 init — no cable plugged in anywhere).
    pub fn init(nodes: u8, ports: u8) -> Net {
        let shared = Shared {
            nodes,
            ports,
            far: vec![None; nodes as usize * ports as usize],
            cut: vec![false; nodes as usize * ports as usize],
            alive: vec![true; nodes as usize],
            inbox: (0..nodes).map(|_| Vec::new()).collect(),
            heads: vec![0; nodes as usize],
            limit_bytes: 4 << 20,
            sent: std::sync::atomic::AtomicU64::new(0),
        };
        Net {
            shared: Arc::new(Mutex::new(shared)),
        }
    }

    /// Plug a cable between (a, a_port) and (b, b_port) (upstream
    /// fake_net.zig:66 cable).
    pub fn cable(&self, a: u8, a_port: LinkId, b: u8, b_port: LinkId) {
        let mut s = self.shared.lock().unwrap();
        let ports = s.ports as usize;
        let at = |node: u8, port: LinkId| node as usize * ports + port as usize;
        s.far[at(a, a_port)] = Some(End {
            node: b,
            port: b_port,
        });
        s.far[at(b, b_port)] = Some(End {
            node: a,
            port: a_port,
        });
    }

    /// Cut (or mend) the cable at one end; both ends see it down
    /// (upstream fake_net.zig:72 setCut).
    pub fn set_cut(&self, a: u8, a_port: LinkId, cut: bool) {
        let mut s = self.shared.lock().unwrap();
        let ports = s.ports as usize;
        let at = |node: u8, port: LinkId| node as usize * ports + port as usize;
        s.cut[at(a, a_port)] = cut;
        if let Some(f) = s.far[at(a, a_port)] {
            s.cut[at(f.node, f.port)] = cut;
        }
    }

    /// A crash drops everything queued for the node; its links read down
    /// at both ends (upstream fake_net.zig:78 kill).
    pub fn kill(&self, node: u8) {
        let mut s = self.shared.lock().unwrap();
        s.alive[node as usize] = false;
        s.inbox[node as usize].clear();
        s.heads[node as usize] = 0;
    }

    pub fn revive(&self, node: u8) {
        self.shared.lock().unwrap().alive[node as usize] = true;
    }

    /// The link's up state: a far end, no cut, both ends alive (upstream
    /// fake_net.zig:93 up).
    fn up(s: &Shared, node: u8, port: LinkId) -> Option<End> {
        let at = node as usize * s.ports as usize + port as usize;
        let f = s.far[at]?;
        if s.cut[at] || !s.alive[node as usize] || !s.alive[f.node as usize] {
            return None;
        }
        Some(f)
    }

    /// Rank `node`'s endpoint (upstream fake_net.zig:99 transport).
    pub fn transport(&self, node: u8) -> Endpoint {
        Endpoint {
            shared: Arc::clone(&self.shared),
            me: node,
        }
    }

    /// The sends so far (upstream's `sent` counter).
    pub fn sent(&self) -> u64 {
        self.shared
            .lock()
            .unwrap()
            .sent
            .load(std::sync::atomic::Ordering::Acquire)
    }
}

impl Transport for Endpoint {
    fn send(&mut self, link: LinkId, bytes: &[u8]) -> Result<(), TransportError> {
        let mut s = self.shared.lock().unwrap();
        if bytes.len() > s.limit_bytes {
            return Err(TransportError::TooLarge);
        }
        if link >= s.ports {
            return Err(TransportError::LinkDown);
        }
        let Some(f) = Net::up(&s, self.me, link) else {
            return Err(TransportError::LinkDown);
        };
        // upstream maps the dupe's allocation failure to LinkDown; the
        // port's to_vec aborts on OOM
        s.inbox[f.node as usize].push(Message {
            port: f.port,
            bytes: bytes.to_vec(),
        });
        s.sent
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    fn recv(&mut self, buf: &mut [u8]) -> Option<Received> {
        let mut s = self.shared.lock().unwrap();
        if !s.alive[self.me as usize] {
            return None;
        }
        let me = self.me as usize;
        let head = s.heads[me];
        if head == s.inbox[me].len() {
            s.inbox[me].clear();
            s.heads[me] = 0;
            return None;
        }
        // the message copies out of the queue (upstream frees the bytes
        // after the copy — the port's take is its shape)
        let m = std::mem::take(&mut s.inbox[me][head]);
        s.heads[me] += 1;
        if m.bytes.len() > buf.len() {
            // the oversized message stays dropped, as upstream's free
            // drops it
            return None;
        }
        buf[..m.bytes.len()].copy_from_slice(&m.bytes);
        Some(Received {
            link: m.port,
            len: m.bytes.len(),
        })
    }

    fn links(&self, out: &mut [Link]) -> usize {
        let s = self.shared.lock().unwrap();
        let mut k = 0usize;
        for p in 0..s.ports {
            if k == out.len() {
                break;
            }
            if s.far[self.me as usize * s.ports as usize + p as usize].is_none() {
                continue;
            }
            out[k] = Link {
                id: p,
                up: Net::up(&s, self.me, p).is_some(),
                ..Link::default()
            };
            k += 1;
        }
        k
    }

    fn limit(&self) -> usize {
        self.shared.lock().unwrap().limit_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cables_carry_messages_in_order_cuts_and_crashes_take_links_down() {
        // upstream fake_net.zig:163's test
        let net = Net::init(3, 4);
        net.cable(0, 1, 1, 2);
        let mut a = net.transport(0);
        let mut b = net.transport(1);
        a.send(1, b"one").unwrap();
        a.send(1, b"two").unwrap();
        let mut buf = [0u8; 16];
        let r1 = b.recv(&mut buf).unwrap();
        assert_eq!(r1.link, 2);
        assert_eq!(&buf[..r1.len], b"one");
        let r2 = b.recv(&mut buf).unwrap();
        assert_eq!(&buf[..r2.len], b"two");
        assert_eq!(b.recv(&mut buf), None);
        assert_eq!(a.send(0, b"x"), Err(TransportError::LinkDown));
        let mut ls = [Link::default(); 4];
        assert_eq!(a.links(&mut ls), 1);
        assert!(ls[0].up && ls[0].id == 1);
        net.set_cut(1, 2, true);
        assert_eq!(a.send(1, b"x"), Err(TransportError::LinkDown));
        let _ = a.links(&mut ls);
        assert!(!ls[0].up);
        net.set_cut(0, 1, false);
        a.send(1, b"back").unwrap();
        net.kill(1);
        assert_eq!(b.recv(&mut buf), None);
        assert_eq!(a.send(1, b"x"), Err(TransportError::LinkDown));
        // the crash dropped the queued message too
        net.revive(1);
        assert_eq!(b.recv(&mut buf), None);
    }
}
