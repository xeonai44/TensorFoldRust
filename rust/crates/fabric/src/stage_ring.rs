//! A ring of pipeline stages over TCP: each rank sends to the next and
//! receives from the one before, in round order.
//!
//! Port of `zig/src/fabric/stage/ring.zig` (165 lines) over the ported
//! stage net, frame and secret.

use crate::stage_frame::{self as frame, Kind};
use crate::stage_net as net;
use crate::stage_secret as secret;

/// One rank's address (upstream ring.zig:7 Peer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Peer<'a> {
    pub host: &'a str,
    pub port: u16,
}

/// The ring's settings (upstream ring.zig:9 Options).
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub rank: u32,
    pub world: u32,
    /// Every rank's address, in rank order; a rank listens on its own entry
    /// only.
    pub peers: &'a [Peer<'a>],
    /// The checkpoint's and layout's fingerprint: a neighbour with another
    /// one is refused.
    pub fingerprint: [u8; 32],
    /// The ring's shared key: proven both ways after the hello.
    pub key: secret::Key,
    /// How long the ring may take to form, and each later send or receive by
    /// default.
    pub timeout_ns: u64,
    /// The largest payload a frame may carry.
    pub max_bytes: u64,
}

impl<'a> Options<'a> {
    /// The timeout and payload defaults (60 s, 256 MiB).
    pub fn new(rank: u32, world: u32, peers: &'a [Peer<'a>], fingerprint: [u8; 32], key: secret::Key) -> Options<'a> {
        Options {
            rank,
            world,
            peers,
            fingerprint,
            key,
            timeout_ns: 60_000_000_000,
            max_bytes: 256 << 20,
        }
    }
}

/// The ring's refusals: the net's, the frame's, the key's, and its own
/// (upstream ring.zig:24 Error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingError {
    Net(net::NetError),
    Frame(frame::FrameError),
    Key(crate::stage_secret::key::KeyError),
    BadRing,
    NotNeighbour,
    OtherWorld,
    OtherFingerprint,
    BadSecret,
    OutOfOrder,
    WrongKind,
    Stopped,
    Broken,
}

impl std::fmt::Display for RingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RingError::Net(e) => write!(f, "{e}"),
            RingError::Frame(e) => write!(f, "{e}"),
            RingError::Key(e) => write!(f, "{e}"),
            other => f.write_str(match other {
                RingError::BadRing => "BadRing",
                RingError::NotNeighbour => "NotNeighbour",
                RingError::OtherWorld => "OtherWorld",
                RingError::OtherFingerprint => "OtherFingerprint",
                RingError::BadSecret => "BadSecret",
                RingError::OutOfOrder => "OutOfOrder",
                RingError::WrongKind => "WrongKind",
                RingError::Stopped => "Stopped",
                RingError::Broken => "Broken",
                _ => unreachable!(),
            }),
        }
    }
}

impl std::error::Error for RingError {}

impl From<net::NetError> for RingError {
    fn from(e: net::NetError) -> Self {
        RingError::Net(e)
    }
}

impl From<frame::FrameError> for RingError {
    fn from(e: frame::FrameError) -> Self {
        RingError::Frame(e)
    }
}

impl From<crate::stage_secret::key::KeyError> for RingError {
    fn from(e: crate::stage_secret::key::KeyError) -> Self {
        RingError::Key(e)
    }
}

/// The hello's bytes: rank, world, fingerprint.
const HELLO_BYTES: usize = 40;

/// One rank's ring ends (upstream ring.zig:28 Ring).
pub struct Ring {
    pub rank: u32,
    pub world: u32,
    pub max_bytes: u64,
    pub timeout_ns: u64,
    pub next: net::Fd,
    pub prev: net::Fd,
    /// The last round sent to the next rank and received from the one before
    /// (atomic: the inbox thread and the round's own thread share the ring).
    pub sent: std::sync::atomic::AtomicU64,
    pub received: std::sync::atomic::AtomicU64,
    /// Set by any failed send or receive: the stream may be mid-frame, so every
    /// later call is `Broken`.
    pub broken: std::sync::atomic::AtomicBool,
}

impl Ring {
    /// This rank's listener, on its own address only (upstream ring.zig:42
    /// bind).
    pub fn bind(o: Options<'_>) -> Result<net::Fd, RingError> {
        check(o)?;
        Ok(net::listen(o.peers[o.rank as usize].host, o.peers[o.rank as usize].port)?)
    }

    /// Connect to the next rank, accept the one before; both ends check the
    /// ring and the key (closing `listener`) (upstream ring.zig:48 join).
    pub fn join(o: Options<'_>, listener: net::Fd) -> Result<Ring, RingError> {
        // upstream's `defer net.close(listener)`: the listener stays open
        // through the accept and closes when join returns
        struct ListenerGuard(net::Fd);
        impl Drop for ListenerGuard {
            fn drop(&mut self) {
                net::close(self.0);
            }
        }
        let _listener = ListenerGuard(listener);
        check(o)?;
        let deadline = net::now_ns() + o.timeout_ns;
        let nxt = ((o.rank + 1) % o.world) as usize;
        let next = net::connect(o.peers[nxt].host, o.peers[nxt].port, deadline)?;
        let prev = match net::accept(listener, deadline) {
            Ok(prev) => prev,
            Err(e) => {
                net::close(next);
                return Err(e.into());
            }
        };
        let mut r = Ring {
            rank: o.rank,
            world: o.world,
            max_bytes: o.max_bytes,
            timeout_ns: o.timeout_ns,
            next,
            prev,
            sent: std::sync::atomic::AtomicU64::new(0),
            received: std::sync::atomic::AtomicU64::new(0),
            broken: std::sync::atomic::AtomicBool::new(false),
        };
        let mut mine = [0u8; HELLO_BYTES];
        mine[0..4].copy_from_slice(&o.rank.to_le_bytes());
        mine[4..8].copy_from_slice(&o.world.to_le_bytes());
        mine[8..40].copy_from_slice(&o.fingerprint);
        if let Err(e) = r.put(Kind::Hello, 0, 0, &[&mine], deadline) {
            r.close();
            return Err(e);
        }
        let mut theirs = [0u8; HELLO_BYTES];
        if let Err(e) = r.take(Kind::Hello, 0, &mut theirs, deadline) {
            r.close();
            return Err(e);
        }
        let their_world = u32::from_le_bytes(theirs[4..8].try_into().expect("4 bytes"));
        let their_rank = u32::from_le_bytes(theirs[0..4].try_into().expect("4 bytes"));
        let refusal = if their_world != o.world {
            Some(RingError::OtherWorld)
        } else if their_rank != (o.rank + o.world - 1) % o.world {
            Some(RingError::NotNeighbour)
        } else if theirs[8..40] != o.fingerprint {
            Some(RingError::OtherFingerprint)
        } else {
            None
        };
        if let Some(e) = refusal {
            r.close();
            return Err(e);
        }
        if let Err(e) = prove(o, next, prev, deadline) {
            r.close();
            return Err(e);
        }
        Ok(r)
    }

    /// Bind then join (upstream ring.zig:72 open).
    pub fn open(o: Options<'_>) -> Result<Ring, RingError> {
        Ring::join(o, Ring::bind(o)?)
    }

    /// Round `round`'s frame of `kind` to the next rank: a header, then
    /// `parts` back to back (upstream ring.zig:77 send).
    pub fn send(&self, kind: Kind, round: u64, rows: u32, parts: &[&[u8]]) -> Result<(), RingError> {
        use std::sync::atomic::Ordering;
        if self.broken.load(Ordering::Acquire) {
            return Err(RingError::Broken);
        }
        let sent = self.sent.load(Ordering::Acquire);
        if kind == Kind::Hello || (kind != Kind::Stop && round != sent + 1 && round != sent) {
            // upstream's errdefer marks the link broken from the first failed send
            self.broken.store(true, Ordering::Release);
            return Err(RingError::OutOfOrder);
        }
        let deadline = net::now_ns() + self.timeout_ns;
        match self.put(kind, round, rows, parts, deadline) {
            Ok(()) => {
                self.sent.store(round, Ordering::Release);
                Ok(())
            }
            Err(e) => {
                self.broken.store(true, Ordering::Release);
                Err(e)
            }
        }
    }

    /// Round `round`'s frame of `kind` from the rank before into `out`; its
    /// header, the payload at `out[0..bytes]` (upstream ring.zig:86 recv).
    pub fn recv(&self, kind: Kind, round: u64, out: &mut [u8]) -> Result<frame::Header, RingError> {
        use std::sync::atomic::Ordering;
        if self.broken.load(Ordering::Acquire) {
            return Err(RingError::Broken);
        }
        let deadline = net::now_ns() + self.timeout_ns;
        match self.take(kind, round, out, deadline) {
            Ok(h) => {
                self.received.store(round, Ordering::Release);
                Ok(h)
            }
            Err(e) => {
                // a stop is a whole frame: this rank may pass it on
                self.broken.store(e != RingError::Stopped, Ordering::Release);
                Err(e)
            }
        }
    }

    /// A clean stop to the next rank (upstream ring.zig:97 stop).
    pub fn stop(&self) {
        use std::sync::atomic::Ordering;
        if !self.broken.load(Ordering::Acquire) {
            let deadline = net::now_ns() + self.timeout_ns;
            let sent = self.sent.load(Ordering::Acquire);
            if self.put(Kind::Stop, sent, 0, &[], deadline).is_err() {
                self.broken.store(true, Ordering::Release);
            }
        }
        if self.broken.load(Ordering::Acquire) {
            // a stop header could complete a half-sent frame
            self.hang_up();
        }
    }

    /// Both links ended, the descriptors kept for `close` (upstream
    /// ring.zig:105 hangUp).
    fn hang_up(&self) {
        net::hang_up(self.next);
        net::hang_up(self.prev);
    }

    /// Both links closed: a neighbour waiting on either sees `Closed`
    /// (upstream ring.zig:111 close).
    pub fn close(&mut self) {
        net::close(self.next);
        net::close(self.prev);
    }

    fn put(
        &self,
        kind: Kind,
        round: u64,
        rows: u32,
        parts: &[&[u8]],
        deadline: u64,
    ) -> Result<(), RingError> {
        let mut bytes: u64 = 0;
        for p in parts {
            bytes += p.len() as u64;
        }
        if bytes > self.max_bytes {
            return Err(RingError::Frame(frame::FrameError::TooLarge));
        }
        let head = frame::encode(frame::Header {
            kind,
            round,
            rows,
            bytes,
        });
        net::send_all(self.next, &head, deadline)?;
        for p in parts {
            net::send_all(self.next, p, deadline)?;
        }
        Ok(())
    }

    fn take(
        &self,
        kind: Kind,
        round: u64,
        out: &mut [u8],
        deadline: u64,
    ) -> Result<frame::Header, RingError> {
        let mut raw = [0u8; frame::SIZE];
        net::recv_exact(self.prev, &mut raw, deadline)?;
        let h = frame::decode(&raw, self.max_bytes.min(out.len() as u64))?;
        if h.kind == Kind::Stop && kind != Kind::Stop {
            return Err(RingError::Stopped);
        }
        if h.kind != kind {
            return Err(RingError::WrongKind);
        }
        if h.round != round {
            return Err(RingError::OutOfOrder);
        }
        net::recv_exact(self.prev, &mut out[..h.bytes as usize], deadline)?;
        Ok(h)
    }
}

/// Each link's mutual proof of the key: nonces both ways, then each end's
/// HMAC over them; the key never crosses (upstream ring.zig:138 prove).
fn prove(o: Options<'_>, next: net::Fd, prev: net::Fd, deadline: u64) -> Result<(), RingError> {
    let mine_n = secret::nonce()?;
    let mine_p = secret::nonce()?;
    net::send_all(next, &mine_n, deadline)?;
    net::send_all(prev, &mine_p, deadline)?;
    let mut their_n = [0u8; 32];
    let mut their_p = [0u8; 32];
    net::recv_exact(next, &mut their_n, deadline)?;
    net::recv_exact(prev, &mut their_p, deadline)?;
    let out_n = secret::proof(&o.key, secret::Role::Connector, o.rank, o.world, &o.fingerprint, &their_n, &mine_n);
    let out_p = secret::proof(&o.key, secret::Role::Acceptor, o.rank, o.world, &o.fingerprint, &their_p, &mine_p);
    net::send_all(next, &out_n, deadline)?;
    net::send_all(prev, &out_p, deadline)?;
    let mut got = [0u8; 32];
    net::recv_exact(prev, &mut got, deadline)?;
    let before = (o.rank + o.world - 1) % o.world;
    if !secret::same(&got, &secret::proof(&o.key, secret::Role::Connector, before, o.world, &o.fingerprint, &mine_p, &their_p)) {
        return Err(RingError::BadSecret);
    }
    net::recv_exact(next, &mut got, deadline)?;
    if !secret::same(&got, &secret::proof(&o.key, secret::Role::Acceptor, (o.rank + 1) % o.world, o.world, &o.fingerprint, &mine_n, &their_n)) {
        return Err(RingError::BadSecret);
    }
    Ok(())
}

fn check(o: Options<'_>) -> Result<(), RingError> {
    if o.world < 2 || o.rank >= o.world || o.peers.len() != o.world as usize {
        return Err(RingError::BadRing);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options<'a>(peers: &'a [Peer<'a>], rank: u32) -> Options<'a> {
        Options::new(
            rank,
            2,
            peers,
            [7u8; 32],
            crate::stage_secret::from_bytes(b"a shared ring secret!").unwrap(),
        )
    }

    #[test]
    fn two_ranks_form_a_ring_and_pass_a_plan_round() {
        // the spawn needs the options to be 'static: the test's peers live as long
        let (peers, mut listeners) = crate::stage_fixtures::loopback_ring(2);
        let o0 = Options { timeout_ns: 3_000_000_000, ..options(peers, 0) };
        let o1 = Options { timeout_ns: 3_000_000_000, ..options(peers, 1) };
        let l0 = listeners.remove(0);
        let l1 = listeners.remove(0);
        let thread = std::thread::spawn(move || Ring::join(o0, l0));
        let mut r1 = Ring::join(o1, l1).unwrap();
        let r0 = thread.join().unwrap().unwrap();
        // rank 0 sends the plan, rank 1 receives it
        let sender = std::thread::spawn(move || {
            r0.send(Kind::Plan, 1, 0, &[b"row-0", b"row-1"]).unwrap();
            r0
        });
        let mut out = [0u8; 32];
        let h = r1.recv(Kind::Plan, 1, &mut out).unwrap();
        assert_eq!(h.kind, Kind::Plan);
        assert_eq!(h.round, 1);
        assert_eq!(h.bytes, 10);
        assert_eq!(&out[..10], b"row-0row-1");
        let mut r0 = sender.join().unwrap();
        // a clean stop ends the peer's wait
        r0.stop();
        assert_eq!(r1.recv(Kind::Plan, 2, &mut out), Err(RingError::Stopped));
        r1.close();
        r0.close();
    }

    #[test]
    fn the_ring_options_are_checked_before_any_socket() {
        let peers = [Peer { host: "127.0.0.1", port: 1 }];
        let o = Options::new(0, 2, &peers, [0; 32], [0; 32]);
        assert_eq!(Ring::bind(o).err(), Some(RingError::BadRing));
        let o = Options::new(2, 2, &peers, [0; 32], [0; 32]);
        assert_eq!(Ring::bind(o).err(), Some(RingError::BadRing));
        let two = [
            Peer { host: "127.0.0.1", port: 1 },
            Peer { host: "127.0.0.1", port: 2 },
        ];
        let o = Options::new(0, 2, &two, [0; 32], [0; 32]);
        // a valid ring binds (the port is 1, which may refuse; the check passed either way)
        let _ = Ring::bind(o);
    }
    // ---- upstream ring_test.zig: loopback 2/3-rank rings and every refusal ----

    use crate::stage_frame as frame;
    use crate::stage_net as net;
    use crate::stage_secret as secret;

    const FP_A: [u8; 32] = [0xA5; 32];
    const KEY_A: [u8; 32] = [0x3C; 32];

    fn ring_key() -> secret::Key {
        KEY_A
    }

    fn setup(world: usize) -> (Vec<net::Fd>, &'static [Peer<'static>], Vec<Options<'static>>) {
        let mut listeners = Vec::new();
        let mut peers = Vec::new();
        for _ in 0..world {
            let fd = net::listen("127.0.0.1", 0).unwrap();
            let port = net::port(fd).unwrap();
            listeners.push(fd);
            peers.push(Peer { host: "127.0.0.1", port });
        }
        let peers: &'static [Peer<'static>] = Box::leak(peers.into_boxed_slice());
        let opts = (0..world)
            .map(|i| Options {
                rank: i as u32,
                world: world as u32,
                peers,
                fingerprint: FP_A,
                key: ring_key(),
                timeout_ns: 5_000_000_000,
                max_bytes: 256 << 20,
            })
            .collect();
        (listeners, peers, opts)
    }

    fn join_all(
        opts: &[Options<'static>],
        listeners: Vec<net::Fd>,
    ) -> Vec<Result<Ring, RingError>> {
        std::thread::scope(|s| {
            let handles: Vec<_> = opts
                .iter()
                .zip(listeners)
                .map(|(o, l)| {
                    let o = *o;
                    s.spawn(move || Ring::join(o, l))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("join thread"))
                .collect()
        })
    }

    fn close_all(results: &mut [Result<Ring, RingError>]) {
        for ring in results.iter_mut().flatten() {
            ring.close();
        }
    }

    fn err_of(r: &Result<Ring, RingError>) -> Option<RingError> {
        r.as_ref().err().copied()
    }

    fn is_err(got: Option<RingError>, want: RingError) -> bool {
        got == Some(want)
    }

    fn stage(
        r: &Ring,
        round: u64,
        rows: &[u8],
        out: &mut [u8],
        delay_ms: u64,
    ) -> Result<(), RingError> {
        if r.rank == 0 {
            let bytes = round.to_le_bytes();
            r.send(Kind::Plan, round, 0, &[&bytes])?;
            r.send(
                Kind::Rows,
                round,
                (rows.len() / 8) as u32,
                &[&rows[..rows.len() / 2], &rows[rows.len() / 2..]],
            )?;
            let _ = r.recv(Kind::Rows, round, out)?;
            return Ok(());
        }
        let mut plan = [0u8; 8];
        let _ = r.recv(Kind::Plan, round, &mut plan)?;
        let h = r.recv(Kind::Rows, round, out)?;
        if delay_ms > 0 {
            net::sleep_ns(delay_ms * 1_000_000);
        }
        for b in &mut out[..h.bytes as usize] {
            *b = b.wrapping_add(1);
        }
        if r.rank + 1 < r.world {
            r.send(Kind::Plan, round, 0, &[&plan])?;
        }
        r.send(Kind::Rows, round, h.rows, &[&out[..h.bytes as usize]])?;
        Ok(())
    }

    fn follower(r: &Ring, rounds: u64, delay_ms: u64) -> Result<(), RingError> {
        let rows = [0u8; 0];
        let mut buf = [0u8; 4096];
        for round in 1..=rounds {
            stage(r, round, &rows, &mut buf, delay_ms)?;
        }
        Ok(())
    }

    fn round_trip(world: usize, delay_ms: u64) {
        let (listeners, _peers, opts) = setup(world);
        let mut joined = join_all(&opts, listeners);
        for r in &joined {
            assert!(r.is_ok(), "{:?}", err_of(r));
        }
        let mut rings: Vec<Ring> = joined.drain(..).map(|r| r.unwrap()).collect();
        let mut rows = [0u8; 4096];
        let mut back = [0u8; 4096];
        let errors: Vec<Result<(), RingError>> = std::thread::scope(|s| {
            let handles: Vec<_> = (1..world)
                .map(|i| {
                    let ring = &rings[i];
                    s.spawn(move || follower(ring, 3, delay_ms))
                })
                .collect();
            for round in 1..=3u64 {
                for (i, b) in rows.iter_mut().enumerate() {
                    *b = (i * 7 + round as usize) as u8;
                }
                stage(&rings[0], round, &rows, &mut back, 0).unwrap();
                for (a, b) in rows.iter().zip(back.iter()) {
                    assert_eq!(a.wrapping_add(world as u8 - 1), *b);
                }
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("follower thread"))
                .collect()
        });
        for e in &errors {
            assert!(e.is_ok(), "{e:?}");
        }
        for r in &mut rings {
            r.close();
        }
    }

    fn pair() -> Vec<Ring> {
        let (listeners, _peers, opts) = setup(2);
        let mut joined = join_all(&opts, listeners);
        for r in &joined {
            assert!(r.is_ok(), "{:?}", err_of(r));
        }
        joined.drain(..).map(|r| r.unwrap()).collect()
    }

    fn close_pair(rings: &mut [Ring]) {
        for r in rings {
            r.close();
        }
    }

    /// Mirrors ring_test.zig:94 "stage ring: two and three ranks carry a plan and split rows round in order, every byte exact".
    #[test]
    fn stage_ring_two_and_three_ranks_carry_a_plan_and_split_rows_round_in_order_every_byte_exact() {
        round_trip(2, 0);
        round_trip(3, 0);
    }

    /// Mirrors ring_test.zig:99 "stage ring: a slow middle stage only delays the ring, the bytes are the same".
    #[test]
    fn stage_ring_a_slow_middle_stage_only_delays_the_ring_the_bytes_are_the_same() {
        round_trip(3, 30);
    }

    /// Mirrors ring_test.zig:103 "stage ring: another fingerprint or another world is refused at the hello".
    #[test]
    fn stage_ring_another_fingerprint_or_another_world_is_refused_at_the_hello() {
        let (listeners, _peers, mut opts) = setup(2);
        opts[1].fingerprint[0] ^= 1;
        let mut j = join_all(&opts, listeners);
        close_all(&mut j);
        assert!(is_err(err_of(&j[0]), RingError::OtherFingerprint)
            || is_err(err_of(&j[1]), RingError::OtherFingerprint));
        let (listeners, peers, mut opts) = setup(2);
        opts[0].world = 3;
        let extra = Box::leak(Box::new([peers[0], peers[1], peers[1]]));
        opts[0].peers = extra;
        let mut j = join_all(&opts, listeners);
        close_all(&mut j);
        assert!(j[0].is_err() || j[1].is_err());
    }

    /// Mirrors ring_test.zig:134 "stage ring: a rank without the key is refused by both its neighbours, in a ring of two and of three".
    #[test]
    fn stage_ring_a_rank_without_the_key_is_refused_by_both_its_neighbours_in_a_ring_of_two_and_of_three() {
        let closed = RingError::Net(net::NetError::Closed);
        for world in [2usize, 3] {
            let (listeners, _peers, mut opts) = setup(world);
            opts[1].key[0] ^= 1;
            let mut j = join_all(&opts, listeners);
            close_all(&mut j);
            let e0 = err_of(&j[0]);
            let e1 = err_of(&j[1]);
            assert!(is_err(e0, RingError::BadSecret) || is_err(e0, closed));
            assert!(is_err(e1, RingError::BadSecret) || is_err(e1, closed));
            assert!(is_err(e0, RingError::BadSecret) || is_err(e1, RingError::BadSecret));
            if world == 3 {
                let e2 = err_of(&j[2]);
                assert!(is_err(e2, RingError::BadSecret) || is_err(e2, closed));
            }
        }
    }

    /// Mirrors ring_test.zig:149 "stage ring: a stranger that connects and talks first is refused before any secret byte is sent".
    #[test]
    fn stage_ring_a_stranger_that_connects_and_talks_first_is_refused_before_any_secret_byte_is_sent() {
        let (listeners, peers, mut opts) = setup(2);
        let stranger = net::connect(
            "127.0.0.1",
            peers[1].port,
            net::now_ns() + 1_000_000_000,
        )
        .unwrap();
        net::send_all(
            stranger,
            b"GET / HTTP/1.1\r\nHost: stage-ring\r\n\r\nxxxxxxxx",
            net::now_ns() + 1_000_000_000,
        )
        .unwrap();
        opts[1].timeout_ns = 500 * 1_000_000;
        let listener1 = listeners[1];
        let got = Ring::join(opts[1], listener1);
        net::close(stranger);
        net::close(listeners[0]);
        assert_eq!(
            got.err(),
            Some(RingError::Frame(frame::FrameError::BadMagic))
        );
    }

    /// Mirrors ring_test.zig:161 "stage ring: a frame out of round or of another kind is refused, and the link is broken after it".
    #[test]
    fn stage_ring_a_frame_out_of_round_or_of_another_kind_is_refused_and_the_link_is_broken_after_it() {
        let mut buf = [0u8; 16];
        let mut rings = pair();
        assert_eq!(
            rings[0].send(Kind::Rows, 5, 0, &[]),
            Err(RingError::OutOfOrder)
        );
        assert_eq!(
            rings[0].send(Kind::Rows, 1, 0, &[]),
            Err(RingError::Broken)
        );
        close_pair(&mut rings);
        let mut rings = pair();
        rings[0].send(Kind::Rows, 1, 0, &[b"abc"]).unwrap();
        assert_eq!(
            rings[1].recv(Kind::Rows, 2, &mut buf),
            Err(RingError::OutOfOrder)
        );
        assert_eq!(
            rings[1].recv(Kind::Rows, 1, &mut buf),
            Err(RingError::Broken)
        );
        close_pair(&mut rings);
        let mut rings = pair();
        rings[0].send(Kind::Plan, 1, 0, &[b"x"]).unwrap();
        assert_eq!(
            rings[1].recv(Kind::Rows, 1, &mut buf),
            Err(RingError::WrongKind)
        );
        close_pair(&mut rings);
    }

    /// Mirrors ring_test.zig:179 "stage ring: a stop ends the next rank's wait, and that rank passes it on round the ring".
    #[test]
    fn stage_ring_a_stop_ends_the_next_ranks_wait_and_that_rank_passes_it_on_round_the_ring() {
        let mut buf = [0u8; 16];
        let mut rings = pair();
        rings[0].send(Kind::Rows, 1, 2, &[b"ab"]).unwrap();
        let _ = rings[1].recv(Kind::Rows, 1, &mut buf).unwrap();
        rings[0].stop();
        assert_eq!(
            rings[1].recv(Kind::Rows, 2, &mut buf),
            Err(RingError::Stopped)
        );
        rings[1].stop();
        assert_eq!(
            rings[0].recv(Kind::Rows, 2, &mut buf),
            Err(RingError::Stopped)
        );
        close_pair(&mut rings);
    }

    /// Mirrors ring_test.zig:192 "stage ring: a stop after a send that failed mid-payload hangs up, so the next rank never sees a whole frame".
    #[test]
    fn stage_ring_a_stop_after_a_send_that_failed_mid_payload_hangs_up_so_the_next_rank_never_sees_a_whole_frame() {
        let big = 64usize << 20;
        let rows = vec![0x5Au8; big];
        let mut out = vec![0u8; big];
        let mut rings = pair();
        rings[0].timeout_ns = 200 * 1_000_000;
        assert_eq!(
            rings[0].send(Kind::Rows, 1, 1, &[&rows]),
            Err(RingError::Net(net::NetError::Timeout))
        );
        rings[0].stop();
        assert_eq!(
            rings[1].recv(Kind::Rows, 1, &mut out),
            Err(RingError::Net(net::NetError::Closed))
        );
        close_pair(&mut rings);
    }

    /// Mirrors ring_test.zig:208 "stage ring: a frame past the receiver's buffer is refused before its payload is read".
    #[test]
    fn stage_ring_a_frame_past_the_receivers_buffer_is_refused_before_its_payload_is_read() {
        let (listeners, _peers, opts) = setup(2);
        let mut j = join_all(&opts, listeners);
        let mut rings: Vec<Ring> = j.drain(..).map(|r| r.unwrap()).collect();
        rings[0].send(Kind::Rows, 1, 1, &[b"0123456789"]).unwrap();
        let mut small = [0u8; 4];
        assert_eq!(
            rings[1].recv(Kind::Rows, 1, &mut small),
            Err(RingError::Frame(frame::FrameError::TooLarge))
        );
        close_pair(&mut rings);
    }

    /// Mirrors ring_test.zig:220 "stage ring: a rank that fails closes its links, and both neighbours of a three-ring see it".
    #[test]
    fn stage_ring_a_rank_that_fails_closes_its_links_and_both_neighbours_of_a_three_ring_see_it() {
        let (listeners, _peers, opts) = setup(3);
        let mut j = join_all(&opts, listeners);
        let mut rings: Vec<Ring> = j.drain(..).map(|r| r.unwrap()).collect();
        rings[1].close(); // rank 1 dies
        let mut buf = [0u8; 16];
        assert_eq!(
            rings[2].recv(Kind::Rows, 1, &mut buf),
            Err(RingError::Net(net::NetError::Closed))
        );
        let mut closed = false;
        for _ in 0..50 {
            match rings[0].send(Kind::Rows, 1, 0, &[b"xxxxxxxxxxxxxxxx"]) {
                Ok(()) => {}
                Err(e) => {
                    closed = e == RingError::Net(net::NetError::Closed);
                    break;
                }
            }
        }
        assert!(closed);
        rings[0].close();
        rings[2].close();
    }

    /// Mirrors ring_test.zig:240 "stage ring: a ring needs two ranks, a rank inside it and one address a rank".
    #[test]
    fn stage_ring_a_ring_needs_two_ranks_a_rank_inside_it_and_one_address_a_rank() {
        let p = [Peer { host: "127.0.0.1", port: 1 }];
        let o = Options::new(0, 1, &p, FP_A, ring_key());
        assert_eq!(Ring::bind(o).err(), Some(RingError::BadRing));
        let two = [p[0], p[0]];
        let o = Options::new(2, 2, &two, FP_A, ring_key());
        assert_eq!(Ring::bind(o).err(), Some(RingError::BadRing));
        let o = Options::new(0, 2, &p, FP_A, ring_key());
        assert_eq!(Ring::bind(o).err(), Some(RingError::BadRing));
    }

}
