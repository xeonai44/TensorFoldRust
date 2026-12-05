//! N ranks' two-sided links in one process: ordered messages per pair,
//! pairs delivered in random interleavings.
//!
//! Port of `zig/src/fabric/sendrecv_fake.zig` (156 lines). Upstream's
//! ctx-pointer endpoints become the port's `Endpoint` holding the
//! shared state by its Arc; the messages' release discipline stays —
//! `next` copies out, `release` frees the slot.

use crate::sendrecv::{Link, SendRecvError};
use std::sync::atomic::{AtomicU64, AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// One peer pair's received messages: the whole ones not yet released,
/// and how many have been handed out (upstream sendrecv_fake.zig:5 Box
/// — the port's name, `box` being a reserved word).
#[derive(Default)]
struct Queue {
    msgs: Vec<Vec<u8>>,
    returned: usize,
}

/// The state every endpoint shares (upstream sendrecv_fake.zig:10
/// Cluster's fields; the spin mutex becomes the port's std Mutex, and
/// the prng's state rides inside it).
struct Shared {
    n: u32,
    queued: bool,
    lock: Mutex<Locked>,
    sent: Vec<AtomicU64>,
    delivered: Vec<AtomicU64>,
}

/// The locked half: per-pair in-flight queues, per-pair received
/// queues, the prng, and the peak queue depth.
struct Locked {
    /// `inflight[a * n + b]`: a→b's messages not yet landed
    inflight: Vec<Vec<Vec<u8>>>,
    /// `queues[a * n + b]`: a's messages landed in b's box
    queues: Vec<Queue>,
    prng: u64,
    peak: usize,
}

/// One rank's endpoint (upstream sendrecv_fake.zig:91 Endpoint — the
/// port holds the shared state by its Arc; the ctx pointer disappears).
#[derive(Clone)]
pub struct Endpoint {
    shared: Arc<Shared>,
    me: u32,
}

/// The fake cluster: the endpoints and the delivery walk (upstream
/// sendrecv_fake.zig:10 Cluster).
pub struct Cluster {
    shared: Arc<Shared>,
    endpoints: Vec<Endpoint>,
}

impl Cluster {
    /// N ranks' links; queued mode holds each pair's messages until a
    /// `deliver_one` pump lands them, immediate mode lands every send
    /// at once (upstream sendrecv_fake.zig:23 init).
    pub fn init(n: u32, queued: bool) -> Cluster {
        let shared = Arc::new(Shared {
            n,
            queued,
            lock: Mutex::new(Locked {
                inflight: (0..n * n).map(|_| Vec::new()).collect(),
                queues: (0..n * n).map(|_| Queue::default()).collect(),
                prng: 0x5eed,
                peak: 0,
            }),
            sent: (0..n).map(|_| AtomicU64::new(0)).collect(),
            delivered: (0..n).map(|_| AtomicU64::new(0)).collect(),
        });
        Cluster {
            endpoints: (0..n)
                .map(|i| Endpoint {
                    shared: Arc::clone(&shared),
                    me: i,
                })
                .collect(),
            shared,
        }
    }

    /// Rank `r`'s endpoint (upstream sendrecv_fake.zig:52 link).
    pub fn link(&self, r: u32) -> Endpoint {
        self.endpoints[r as usize].clone()
    }

    /// Append a message to `dst`'s box for `src`; the caller holds the
    /// lock (upstream sendrecv_fake.zig:61 land).
    fn land(locked: &mut Locked, delivered: &[AtomicU64], n: u32, src: u32, dst: u32, m: Vec<u8>) {
        let b = &mut locked.queues[(dst * n + src) as usize];
        b.msgs.push(m);
        locked.peak = locked.peak.max(b.msgs.len());
        delivered[src as usize].fetch_add(1, Ordering::Release);
    }

    /// Deliver the oldest message of one random non-empty pair; false
    /// when none is in flight (upstream sendrecv_fake.zig:69
    /// deliverOne — the prng's step keeps the interleaving
    /// deterministic).
    pub fn deliver_one(&self) -> bool {
        let mut lock = self.shared.lock.lock().unwrap();
        let k = lock.inflight.len();
        // splitmix64, the port's stand-in for upstream's DefaultPrng
        lock.prng = lock.prng.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = lock.prng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        let start = ((z ^ (z >> 31)) as usize) % k;
        for j in 0..k {
            let at = (start + j) % k;
            if lock.inflight[at].is_empty() {
                continue;
            }
            let m = lock.inflight[at].remove(0);
            let src = (at as u32) / self.shared.n;
            let dst = (at as u32) % self.shared.n;
            Self::land(&mut lock, &self.shared.delivered, self.shared.n, src, dst, m);
            return true;
        }
        false
    }

    /// Every queued message landed (upstream sendrecv_fake.zig:83
    /// pump's tail).
    pub fn drain(&self) {
        while self.deliver_one() {}
    }

    /// Deliver until `stop` is set, then drain (upstream
    /// sendrecv_fake.zig:83 pump).
    pub fn pump(&self, stop: &AtomicBool) {
        while !stop.load(Ordering::Acquire) {
            if !self.deliver_one() {
                std::hint::spin_loop();
            }
        }
        self.drain();
    }

    /// The deepest a box ever grew (upstream sendrecv_fake.zig:21 peak).
    pub fn peak(&self) -> usize {
        self.shared.lock.lock().unwrap().peak
    }
}

impl Link for Endpoint {
    fn rank(&self) -> u32 {
        self.me
    }

    fn size(&self) -> u32 {
        self.shared.n
    }

    fn send(&mut self, peer: u32, bytes: &[u8]) -> Result<(), SendRecvError> {
        if peer >= self.shared.n {
            return Err(SendRecvError::NoSuchRank);
        }
        // upstream maps the dupe's allocation failure to PeerDown; the
        // port's to_vec aborts on OOM, so the branch is unreachable
        let copy = bytes.to_vec();
        self.shared.sent[self.me as usize].fetch_add(1, Ordering::Relaxed);
        let mut lock = self.shared.lock.lock().unwrap();
        if self.shared.queued {
            lock.inflight[(self.me * self.shared.n + peer) as usize].push(copy);
        } else {
            Cluster::land(&mut lock, &self.shared.delivered, self.shared.n, self.me, peer, copy);
        }
        Ok(())
    }

    fn next(&mut self, peer: u32) -> Result<Option<Vec<u8>>, SendRecvError> {
        let mut lock = self.shared.lock.lock().unwrap();
        let b = &mut lock.queues[(self.me * self.shared.n + peer) as usize];
        if b.returned == b.msgs.len() {
            return Ok(None);
        }
        let m = b.msgs[b.returned].clone();
        b.returned += 1;
        Ok(Some(m))
    }

    fn release(&mut self, peer: u32) -> Result<(), SendRecvError> {
        let mut lock = self.shared.lock.lock().unwrap();
        let b = &mut lock.queues[(self.me * self.shared.n + peer) as usize];
        if b.returned == 0 {
            return Err(SendRecvError::Protocol);
        }
        b.msgs.remove(0);
        b.returned -= 1;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), SendRecvError> {
        while self.shared.delivered[self.me as usize].load(Ordering::Acquire)
            < self.shared.sent[self.me as usize].load(Ordering::Relaxed)
        {
            std::hint::spin_loop();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sendrecv::Exchange;

    #[test]
    fn messages_arrive_in_order_per_pair_empty_ones_included_and_stay_until_released() {
        // upstream sendrecv_fake.zig:143's test
        let c = Cluster::init(2, false);
        let mut a = c.link(0);
        let mut b = c.link(1);
        b.send(0, b"").unwrap();
        b.send(0, b"two").unwrap();
        assert_eq!(a.next(1).unwrap().as_deref(), Some(&b""[..]));
        assert_eq!(a.next(1).unwrap().as_deref(), Some(&b"two"[..]));
        assert_eq!(a.next(1).unwrap(), None);
        a.release(1).unwrap();
        a.release(1).unwrap();
        assert_eq!(a.release(1), Err(SendRecvError::Protocol));
    }

    #[test]
    fn an_exchange_walks_its_steps_in_both_directions() {
        // the Exchange over the fake: post, complete, the held releases
        // on the next post. chunks[p] is the piece destined for rank p
        // (upstream sendrecv.zig:61 — "send chunks[p] to each rank p").
        let c = Cluster::init(2, false);
        let mut ea = c.link(0);
        let mut eb = c.link(1);
        let mut xa = Exchange::init(&mut ea);
        let mut xb = Exchange::init(&mut eb);
        let step = xa
            .post(&[&b"a-own"[..], &b"to-b"[..]])
            .expect("the post lands");
        assert_eq!(step, 1);
        xb.post(&[&b"to-a"[..], &b"b-own"[..]]).unwrap();
        let mut out_a = vec![Vec::new(), Vec::new()];
        let mut out_b = vec![Vec::new(), Vec::new()];
        xa.complete(step, &mut out_a).unwrap();
        xb.complete(1, &mut out_b).unwrap();
        assert_eq!(out_a[0], b"a-own");
        assert_eq!(out_a[1], b"to-a");
        assert_eq!(out_b[0], b"to-b");
        assert_eq!(out_b[1], b"b-own");
        // the next step's post releases the held messages, and an
        // uncompleted post refuses as Outstanding
        let step2 = xa.post(&[&b"a2-own"[..], &b"to-b2"[..]]).unwrap();
        assert_eq!(
            xa.post(&[&b""[..], &b""[..]]),
            Err(SendRecvError::Outstanding)
        );
        xb.post(&[&b"to-a2"[..], &b"b2-own"[..]]).unwrap();
        xb.complete(2, &mut out_b).unwrap();
        xa.complete(step2, &mut out_a).unwrap();
        assert_eq!(out_a[1], b"to-a2");
        assert_eq!(out_b[0], b"to-b2");
        assert_eq!(xa.ranks(), 2);
        assert_eq!(xa.my_rank(), 0);
    }

    #[test]
    fn a_queued_cluster_delivers_in_pair_order_through_the_pump() {
        // queued mode: sends wait in flight, the pump lands them in
        // pair order, and flush's sent/delivered counts settle
        let c = Cluster::init(2, true);
        let mut a = c.link(0);
        let mut b = c.link(1);
        b.send(0, b"first").unwrap();
        b.send(0, b"second").unwrap();
        a.send(1, b"back").unwrap();
        // nothing landed yet: the read comes up empty until the pump
        assert_eq!(a.next(1).unwrap(), None);
        c.drain();
        assert_eq!(a.next(1).unwrap().as_deref(), Some(&b"first"[..]));
        assert_eq!(a.next(1).unwrap().as_deref(), Some(&b"second"[..]));
        assert_eq!(b.next(0).unwrap().as_deref(), Some(&b"back"[..]));
        a.release(1).unwrap();
        a.release(1).unwrap();
        b.release(0).unwrap();
        b.flush().unwrap();
        a.flush().unwrap();
        assert!(c.peak() >= 1);
    }

    #[test]
    fn a_silent_peer_times_the_complete_out() {
        // the complete wait's deadline: no pump in queued mode, a short
        // timeout, the PeerTimeout refusal
        let c = Cluster::init(2, true);
        let mut ea = c.link(0);
        let mut xa = Exchange::init(&mut ea);
        xa.timeout_ns = 1_000;
        let chunks: [&[u8]; 2] = [&b""[..], &b""[..]];
        let step = xa.post(&chunks).unwrap();
        let mut out = vec![Vec::new(), Vec::new()];
        assert_eq!(
            xa.complete(step, &mut out),
            Err(SendRecvError::PeerTimeout)
        );
    }

    #[test]
    fn an_unknown_rank_refuses_the_send() {
        let c = Cluster::init(2, false);
        let mut a = c.link(0);
        assert_eq!(a.send(5, b"x"), Err(SendRecvError::NoSuchRank));
    }
}
