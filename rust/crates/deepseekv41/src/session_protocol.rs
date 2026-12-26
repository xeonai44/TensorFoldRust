//! Host control-channel preflight: every rank accepts the same session
//! protocol before model boot plans.
//!
//! Port of `zig/src/families/deepseek_v41/session_protocol.zig` (101 lines)
//! and both its tests. The transport is `std::net::TcpStream` in place of
//! upstream's TP planlink fds (`fabric/tp/planlink.zig:9 max_ranks = 64`); the
//! wire words and the agreement order are identical.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// Upstream: `session_protocol.zig:5  pub const identity`.
pub const IDENTITY: [i64; 2] = [0x4453_5634_3153_4553, 3];
/// Upstream: `session_protocol.zig:6  const timeout_ns`.
const TIMEOUT: Duration = Duration::from_secs(5);
/// Upstream: `planlink.zig:9  pub const max_ranks`.
pub const MAX_RANKS: usize = 64;

/// The module's refusals and transport failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSessionProtocolRank,
    SessionProtocolMismatch,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadSessionProtocolRank => "BadSessionProtocolRank",
            Error::SessionProtocolMismatch => "SessionProtocolMismatch",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

/// A rank's planlink sockets: `streams[peer]` is this rank's connection to
/// `peer` (index own rank is unused).
///
/// Upstream: `planlink.zig:34  pub const PlanLink`.
pub struct PlanLink {
    pub rank: usize,
    pub world: usize,
    pub streams: Vec<Option<TcpStream>>,
}

impl PlanLink {
    /// Upstream: `planlink.zig:55  PlanLink.init`.
    #[must_use]
    pub fn init(rank: usize, world: usize, streams: Vec<Option<TcpStream>>) -> PlanLink {
        PlanLink {
            rank,
            world,
            streams,
        }
    }

    /// Upstream: `planlink.zig` `send` (used by `session_protocol.zig:12`).
    ///
    /// # Errors
    /// [`Error::Io`] when the peer write fails or misses the deadline.
    pub fn send(&mut self, peer: usize, words: &[i64], deadline: Instant) -> Result<(), Error> {
        let stream = self
            .streams
            .get_mut(peer)
            .and_then(Option::as_mut)
            .ok_or(Error::Io)?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(Error::Io);
        }
        stream
            .set_write_timeout(Some(remaining))
            .map_err(|_| Error::Io)?;
        let mut bytes = Vec::with_capacity(words.len() * 8);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        stream.write_all(&bytes).map_err(|_| Error::Io)
    }

    /// Upstream: `planlink.zig` `recv` (used by `session_protocol.zig:16`).
    ///
    /// # Errors
    /// [`Error::Io`] when the peer read fails or misses the deadline.
    pub fn recv(&mut self, peer: usize, words: &mut [i64], deadline: Instant) -> Result<(), Error> {
        let stream = self
            .streams
            .get_mut(peer)
            .and_then(Option::as_mut)
            .ok_or(Error::Io)?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(Error::Io);
        }
        stream
            .set_read_timeout(Some(remaining))
            .map_err(|_| Error::Io)?;
        let mut bytes = vec![0u8; words.len() * 8];
        stream.read_exact(&mut bytes).map_err(|_| Error::Io)?;
        for (w, chunk) in words.iter_mut().zip(bytes.chunks_exact(8)) {
            let mut raw = [0u8; 8];
            raw.copy_from_slice(chunk);
            *w = i64::from_le_bytes(raw);
        }
        Ok(())
    }
}

/// Upstream: `session_protocol.zig:8  pub fn preflight`.
///
/// # Errors
/// [`Error::BadSessionProtocolRank`] or [`Error::SessionProtocolMismatch`].
pub fn preflight(plan: &mut PlanLink) -> Result<(), Error> {
    agree(plan, IDENTITY)
}

fn send(plan: &mut PlanLink, peer: usize, words: &[i64], deadline: Instant) -> Result<(), Error> {
    plan.send(peer, words, deadline)
}

fn recv(plan: &mut PlanLink, peer: usize, words: &mut [i64], deadline: Instant) -> Result<(), Error> {
    plan.recv(peer, words, deadline)
}

/// Upstream: `session_protocol.zig:20  fn agree`.
fn agree(plan: &mut PlanLink, mine: [i64; 2]) -> Result<(), Error> {
    if plan.world == 0 || plan.rank >= plan.world || plan.world > MAX_RANKS {
        return Err(Error::BadSessionProtocolRank);
    }
    if plan.world == 1 {
        return Ok(());
    }
    let deadline = Instant::now() + TIMEOUT;
    let mut peer = [0i64; 2];
    if plan.rank == 0 {
        let mut ok = true;
        for rank in 1..plan.world {
            send(plan, rank, &mine, deadline)?;
            recv(plan, rank, &mut peer, deadline)?;
            ok = ok && mine == peer;
        }
        let verdict = [i64::from(ok)];
        for rank in 1..plan.world {
            send(plan, rank, &verdict, deadline)?;
        }
        if !ok {
            return Err(Error::SessionProtocolMismatch);
        }
        Ok(())
    } else {
        recv(plan, 0, &mut peer, deadline)?;
        send(plan, 0, &mine, deadline)?;
        let mut verdict = [0i64; 1];
        recv(plan, 0, &mut verdict, deadline)?;
        if verdict[0] != 1 || mine != peer {
            return Err(Error::SessionProtocolMismatch);
        }
        Ok(())
    }
}

#[cfg(test)]
fn run(plan: &mut PlanLink, mine: [i64; 2], result: &mut Option<Error>) {
    if let Err(err) = agree(plan, mine) {
        *result = Some(err);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    /// Mirrors `session_protocol.zig:51 test "session protocol: real host plan
    /// sockets accept identical ranks and both refuse either changed
    /// identity"`. Two loopback sockets stand in for the planlink fd pair; rank
    /// 0 carries the accepted verdict to the follower, which proves the
    /// channel still streams words after agreement.
    #[test]
    fn session_protocol_real_sockets_accept_identical_and_refuse_changed_identity() {
        for scenario in 0..3 {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            let port = listener.local_addr().expect("addr").port();
            let follower_fd = TcpStream::connect(("127.0.0.1", port)).expect("connect");
            let (root_fd, _) = listener.accept().expect("accept");
            let mut root_streams: Vec<Option<TcpStream>> = (0..2).map(|_| None).collect();
            let mut follower_streams: Vec<Option<TcpStream>> = (0..2).map(|_| None).collect();
            root_streams[1] = Some(root_fd);
            follower_streams[0] = Some(follower_fd);
            let mut root = PlanLink::init(0, 2, root_streams);
            let mut follower = PlanLink::init(1, 2, follower_streams);
            let mut root_identity = IDENTITY;
            let mut follower_identity = IDENTITY;
            if scenario == 1 {
                root_identity[1] += 1;
            }
            if scenario == 2 {
                follower_identity[0] ^= 1;
            }
            let handle = thread::spawn(move || {
                let mut f_result = None;
                run(&mut follower, follower_identity, &mut f_result);
                (follower, f_result)
            });
            let mut r_result = None;
            run(&mut root, root_identity, &mut r_result);
            let (mut follower, f_result) = handle.join().expect("join");
            let result = [r_result, f_result];
            let expected = if scenario == 0 {
                None
            } else {
                Some(Error::SessionProtocolMismatch)
            };
            for err in result {
                assert_eq!(expected, err);
            }
            if scenario == 0 {
                root.send(1, &[99], Instant::now() + TIMEOUT)
                    .expect("root send");
                let mut next = [0i64; 1];
                follower
                    .recv(0, &mut next, Instant::now() + TIMEOUT)
                    .expect("follower recv");
                assert_eq!(&[99], &next);
            }
        }
    }

    /// Mirrors `session_protocol.zig:85 test "session protocol: solo uses no
    /// sockets and invalid ranks fail before control I/O"`.
    #[test]
    fn session_protocol_solo_uses_no_sockets_and_invalid_ranks_fail_early() {
        let mut plan = PlanLink::init(0, 1, (0..1).map(|_| None).collect());
        preflight(&mut plan).expect("solo preflight");
        plan.world = 0;
        assert_eq!(preflight(&mut plan), Err(Error::BadSessionProtocolRank));
        plan.world = 2;
        plan.rank = 2;
        assert_eq!(preflight(&mut plan), Err(Error::BadSessionProtocolRank));
    }
}
