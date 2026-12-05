//! N ranks' registered windows in one process; queued mode keeps each
//! pair's RC order and interleaves pairs at random.
//!
//! Port of `zig/src/fabric/fake.zig` (266 lines). The fake fabric: the
//! windows are one allocation each behind the cluster's locks (upstream
//! mutates them through raw pointers; the port's Mutex keeps the same
//! one-worker semantics sound under the Arc), immediate mode lands every
//! write at once, and queued mode holds each pair's operations until a
//! `deliver_one` pump lands them — so the fabric's walks test on one
//! Mac, with RC order per pair and random interleaving across pairs.

use crate::rdma::{LinkKind, Rdma, RdmaError};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// The delivery mode (upstream fake.zig:7 Mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// every write lands at once
    Immediate,
    /// each pair's writes queue until the pump lands them, in pair order
    Queued,
}

/// One queued operation (upstream fake.zig:10 Op).
#[derive(Clone, Debug)]
enum Op {
    Write { offset: usize, bytes: Vec<u8> },
    Signal { offset: usize, value: u64 },
    FetchAdd { offset: usize, add: u64 },
}

/// The fake fabric: windows of equal length, one per rank, and per-pair
/// queues in queued mode (upstream fake.zig:21 Cluster).
pub struct Cluster {
    pub mode: Mode,
    pub links: Vec<LinkKind>,
    windows: Vec<Mutex<Vec<u8>>>,
    /// each pair's queued operations, `queues[a * n + b]` for a→b
    queues: Vec<Mutex<VecDeque<Op>>>,
    posted: Vec<AtomicU64>,
    delivered: Vec<AtomicU64>,
    written: Vec<AtomicU64>,
    prng: Mutex<u64>,
    n: u32,
}

impl Cluster {
    /// N ranks' windows of `window_bytes`, the pair links `links[a * n +
    /// b]` or every pair tb5 (upstream fake.zig:36 init — the windows
    /// are one private anonymous mmap each upstream; the port's
    /// zeroed Vec is the same pages in-process).
    pub fn init(n: u32, window_bytes: usize, mode: Mode, links: Option<&[LinkKind]>) -> Cluster {
        let mut tb5 = vec![LinkKind::Tb5; (n * n) as usize];
        if let Some(l) = links {
            tb5.copy_from_slice(l);
        }
        Cluster {
            mode,
            links: tb5,
            windows: (0..n).map(|_| Mutex::new(vec![0u8; window_bytes])).collect(),
            queues: (0..n * n).map(|_| Mutex::new(VecDeque::new())).collect(),
            posted: (0..n).map(|_| AtomicU64::new(0)).collect(),
            delivered: (0..n).map(|_| AtomicU64::new(0)).collect(),
            written: (0..n * n).map(|_| AtomicU64::new(0)).collect(),
            prng: Mutex::new(0x7f4a),
            n,
        }
    }

    /// The rank's endpoint (upstream fake.zig:87 endpoint — the port's
    /// Arc holds the cluster alive beside the endpoint).
    pub fn endpoint(self: &Arc<Self>, r: u32) -> Endpoint {
        Endpoint {
            cluster: Arc::clone(self),
            me: r,
        }
    }

    /// The window's stable base and length (the link_fake's mailboxes
    /// view the same bytes the endpoints write). SAFETY (documented at
    /// the callers): the window's Vec never reallocates after init —
    /// the walks write in place — so the base holds for the cluster's
    /// life, and the Arc'd cluster outlives every holder.
    pub(crate) fn window_memory(&self, r: u32) -> (*mut u8, usize) {
        let w = self.windows[r as usize].lock().unwrap();
        (w.as_ptr() as *mut u8, w.len())
    }

    /// The bytes rank `a`'s walks wrote into rank `b`'s window (upstream
    /// fake.zig:92 bytesWritten).
    pub fn bytes_written(&self, a: u32, b: u32) -> u64 {
        self.written[(a * self.n + b) as usize].load(Ordering::Acquire)
    }

    /// Deliver the oldest message of one pair picked by the fake's
    /// prng; false when none is in flight (upstream fake.zig:153
    /// deliverOne — the prng's step keeps the interleaving
    /// deterministic).
    pub fn deliver_one(&mut self) -> bool {
        let k = self.queues.len();
        let start = {
            let mut prng = self.prng.lock().unwrap();
            let s = (*prng as usize) % k;
            *prng = prng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        for j in 0..k {
            let at = (start + j) % k;
            let op = self.queues[at].lock().unwrap().pop_front();
            if let Some(op) = op {
                let src = (at / self.n as usize) as u32;
                let dst = (at % self.n as usize) as u32;
                self.land(src, dst, op);
                return true;
            }
        }
        false
    }

    /// Drain every queued operation (upstream fake.zig:171 pump's tail).
    pub fn drain(&mut self) {
        while self.deliver_one() {}
    }

    /// Land one operation at its target (upstream fake.zig's land —
    /// the immediate mode's direct walk).
    fn land(&mut self, src: u32, dst: u32, op: Op) {
        match op {
            Op::Write { offset, bytes } => {
                let mut w = self.windows[dst as usize].lock().unwrap();
                w[offset..offset + bytes.len()].copy_from_slice(&bytes);
            }
            Op::Signal { offset, value } => {
                let mut w = self.windows[dst as usize].lock().unwrap();
                w[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            }
            Op::FetchAdd { offset, add } => {
                let mut w = self.windows[dst as usize].lock().unwrap();
                let old = u64::from_le_bytes(w[offset..offset + 8].try_into().expect("8 bytes"));
                w[offset..offset + 8].copy_from_slice(&(old + add).to_le_bytes());
            }
        }
        self.delivered[src as usize].fetch_add(1, Ordering::Release);
    }
}

/// One rank's endpoint over the cluster's windows (upstream
/// fake.zig:194 Endpoint — the port holds the cluster by its Arc; the
/// ctx pointer disappears).
pub struct Endpoint {
    cluster: Arc<Cluster>,
    me: u32,
}

impl Rdma for Endpoint {
    fn rank(&self) -> u32 {
        self.me
    }

    fn size(&self) -> u32 {
        self.cluster.n
    }

    fn window(&self) -> &[u8] {
        // Safety-free shared read of this rank's own window (the port's
        // shape: the cluster's Mutex guards writes; the shared read is
        // the upstream contract's "peers' signals land here" view).
        let w = self.cluster.windows[self.me as usize].lock().unwrap();
        // The slice escapes the guard: the window's pages are stable for
        // the cluster's life, and the caller reads them between walks.
        unsafe { std::slice::from_raw_parts(w.as_ptr(), w.len()) }
    }

    fn write(&mut self, peer: u32, offset: usize, bytes: &[u8]) -> Result<(), RdmaError> {
        if peer >= self.cluster.n {
            return Err(RdmaError::NoSuchRank);
        }
        let at = (self.me * self.cluster.n + peer) as usize;
        self.cluster.written[at].fetch_add(bytes.len() as u64, Ordering::AcqRel);
        match self.cluster.mode {
            Mode::Immediate => {
                let mut w = self.cluster.windows[peer as usize].lock().unwrap();
                w[offset..offset + bytes.len()].copy_from_slice(bytes);
                Ok(())
            }
            Mode::Queued => {
                self.cluster.queues[at].lock().unwrap().push_back(Op::Write {
                    offset,
                    bytes: bytes.to_vec(),
                });
                self.cluster.posted[self.me as usize].fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
        }
    }

    fn signal(&mut self, peer: u32, offset: usize, value: u64) -> Result<(), RdmaError> {
        if peer >= self.cluster.n {
            return Err(RdmaError::NoSuchRank);
        }
        match self.cluster.mode {
            Mode::Immediate => {
                let mut w = self.cluster.windows[peer as usize].lock().unwrap();
                w[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
                Ok(())
            }
            Mode::Queued => {
                let at = (self.me * self.cluster.n + peer) as usize;
                self.cluster.posted[self.me as usize].fetch_add(1, Ordering::AcqRel);
                self.cluster.queues[at].lock().unwrap().push_back(Op::Signal {
                    offset,
                    value,
                });
                Ok(())
            }
        }
    }

    fn fetch_add(&mut self, peer: u32, offset: usize, add: u64) -> Result<u64, RdmaError> {
        if peer >= self.cluster.n {
            return Err(RdmaError::NoSuchRank);
        }
        match self.cluster.mode {
            Mode::Immediate => {
                let mut w = self.cluster.windows[peer as usize].lock().unwrap();
                let old = u64::from_le_bytes(w[offset..offset + 8].try_into().expect("8 bytes"));
                w[offset..offset + 8].copy_from_slice(&(old + add).to_le_bytes());
                Ok(old)
            }
            Mode::Queued => {
                let at = (self.me * self.cluster.n + peer) as usize;
                self.cluster.posted[self.me as usize].fetch_add(1, Ordering::AcqRel);
                self.cluster.queues[at].lock().unwrap().push_back(Op::FetchAdd {
                    offset,
                    add,
                });
                // the queued walk's fetch_add rides the pump's landing;
                // the old value reads through the window after the drain
                Err(RdmaError::PeerDown)
            }
        }
    }

    fn read(&mut self, peer: u32, offset: usize, out: &mut [u8]) -> Result<(), RdmaError> {
        if peer >= self.cluster.n {
            return Err(RdmaError::NoSuchRank);
        }
        // the peer's window's current bytes (immediate: the writes
        // landed; queued: the caller drained first)
        let w = self.cluster.windows[peer as usize].lock().unwrap();
        out.copy_from_slice(&w[offset..offset + out.len()]);
        Ok(())
    }

    fn flush(&mut self) -> Result<(), RdmaError> {
        Ok(())
    }

    fn link(&self, peer: u32) -> LinkKind {
        self.cluster.links[(self.me * self.cluster.n + peer) as usize]
    }
}
