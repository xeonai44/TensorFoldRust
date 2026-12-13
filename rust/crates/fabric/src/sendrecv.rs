//! Two-sided links, as Apple's Thunderbolt RDMA runs every request:
//! ordered messages per peer, received into rings.
//!
//! Port of `zig/src/fabric/sendrecv.zig` (114 lines). Upstream's
//! ptr-plus-vtable `Link` becomes the port's trait, and the messages'
//! "valid until released" views become ownership, as the mailbox
//! tranche established for the payloads — the release discipline stays:
//! a message's slot is freed only by `release`.

use crate::collective;
use crate::words;

/// The two-sided link's failures (upstream sendrecv.zig:6's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SendRecvError {
    TooLarge,
    Outstanding,
    PeerTimeout,
    PeerDown,
    NoSuchRank,
    Protocol,
}

impl std::fmt::Display for SendRecvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            SendRecvError::TooLarge => "TooLarge",
            SendRecvError::Outstanding => "Outstanding",
            SendRecvError::PeerTimeout => "PeerTimeout",
            SendRecvError::PeerDown => "PeerDown",
            SendRecvError::NoSuchRank => "NoSuchRank",
            SendRecvError::Protocol => "Protocol",
        };
        write!(f, "{name}")
    }
}

impl std::error::Error for SendRecvError {}

/// One rank's end of a two-sided link: ordered messages per peer, the
/// oldest first (upstream sendrecv.zig:8 Link — the port's trait, the
/// ctx pointer is `self`).
pub trait Link {
    fn rank(&self) -> u32;
    fn size(&self) -> u32;

    /// Send `bytes` as `peer`'s next message (empty allowed); the
    /// caller's bytes are free once this returns (upstream
    /// sendrecv.zig:16).
    fn send(&mut self, peer: u32, bytes: &[u8]) -> Result<(), SendRecvError>;

    /// The oldest whole message from `peer` not yet returned, copied out
    /// (upstream sendrecv.zig:18's view valid until released — the
    /// port's ownership, the mailbox tranche's established reading; the
    /// slot still waits for `release`).
    fn next(&mut self, peer: u32) -> Result<Option<Vec<u8>>, SendRecvError>;

    /// Free the oldest returned message from `peer` (upstream
    /// sendrecv.zig:20).
    fn release(&mut self, peer: u32) -> Result<(), SendRecvError>;

    /// Return once every posted send has left this rank (upstream
    /// sendrecv.zig:22).
    fn flush(&mut self) -> Result<(), SendRecvError>;
}

/// Lockstep steps over a link: each step one message to and from every
/// peer; a step's messages stay held until the next post (upstream
/// sendrecv.zig:48 Exchange).
pub struct Exchange<'l> {
    link: &'l mut dyn Link,
    step: u64,
    completed: u64,
    held: bool,
    own: Vec<u8>,
    /// The complete wait's deadline (upstream's field default 10 s).
    pub timeout_ns: u64,
}

impl<'l> Exchange<'l> {
    pub fn init(link: &'l mut dyn Link) -> Exchange<'l> {
        assert!((link.size() as usize) <= collective::MAX_RANKS);
        Exchange {
            link,
            step: 0,
            completed: 0,
            held: false,
            own: Vec::new(),
            timeout_ns: 10 * 1_000_000_000,
        }
    }

    /// Release the last step's messages, then send chunks`[p]` to each
    /// rank p; returns the step (upstream sendrecv.zig:62 post).
    pub fn post(&mut self, chunks: &[&[u8]]) -> Result<u64, SendRecvError> {
        if self.completed != self.step {
            return Err(SendRecvError::Outstanding);
        }
        let me = self.link.rank();
        assert!(chunks.len() == self.link.size() as usize);
        if self.held {
            for i in 0..self.link.size() as usize {
                if i != me as usize {
                    self.link.release(i as u32)?;
                }
            }
        }
        self.held = false;
        self.step += 1;
        for (i, c) in chunks.iter().enumerate() {
            if i != me as usize {
                self.link.send(i as u32, c)?;
            }
        }
        self.own = chunks[me as usize].to_vec();
        Ok(self.step)
    }

    /// Wait for every peer's message of `step`; out`[p]` holds it until
    /// the next post (upstream sendrecv.zig:79 complete — the port's
    /// out owns the copies).
    pub fn complete(&mut self, step: u64, out: &mut [Vec<u8>]) -> Result<(), SendRecvError> {
        assert!(step == self.step && out.len() == self.link.size() as usize);
        let me = self.link.rank();
        let deadline = words::now_ns() + self.timeout_ns;
        for (p, o) in out.iter_mut().enumerate() {
            let p = p as u32;
            if p == me {
                *o = self.own.clone();
                continue;
            }
            loop {
                if let Some(m) = self.link.next(p)? {
                    *o = m;
                    break;
                }
                if words::now_ns() > deadline {
                    return Err(SendRecvError::PeerTimeout);
                }
                std::hint::spin_loop();
            }
        }
        self.held = true;
        self.link.flush()?;
        self.completed = step;
        Ok(())
    }

    /// One step: post, then complete (upstream sendrecv.zig:103).
    pub fn exchange(&mut self, chunks: &[&[u8]], out: &mut [Vec<u8>]) -> Result<(), SendRecvError> {
        let step = self.post(chunks)?;
        self.complete(step, out)
    }

    /// The ranks taking part (upstream sendrecv.zig:107 ranks).
    pub fn ranks(&self) -> u32 {
        self.link.size()
    }

    /// This rank's index (upstream sendrecv.zig:111 myRank).
    pub fn my_rank(&self) -> u32 {
        self.link.rank()
    }
}
