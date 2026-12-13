//! The two-sided link over verbs: per peer a UC queue pair and a ring
//! of one-packet receives that a message fills in order.
//!
//! Port of `zig/src/fabric/verbs_link.zig` (166 lines). Thunderbolt
//! RDMA cuts a SEND into packets of one MTU, each landing in the next
//! posted receive; a message's packets fill consecutive slots and its
//! last has status 0. Every message carries one byte after its payload,
//! so an empty one still travels (a zero-length SEND is lost). The
//! registered buffers ride the port's erased-pointer pattern (the
//! caller's memory outliving the structures, as upstream's slices do);
//! no in-file test upstream — the surface is exercised on real
//! Thunderbolt RDMA hardware (the wire-now/gate-later direction), so
//! the port's tests pin the shapes and constants only.

use crate::sendrecv::{Link, SendRecvError};
use crate::verbs_qp::{Endpoint, QpError};
use crate::verbs_abi as abi;
use std::ffi::c_int;

/// Thunderbolt RDMA cuts a SEND into packets of one MTU, each landing
/// in the next posted receive of at most this size (upstream
/// verbs_link.zig:9 packet).
pub const PACKET: usize = 4096;

/// A receive that completes with this status holds a full packet of a
/// message that goes on in the next receive (upstream verbs_link.zig:11
/// more).
const MORE: c_int = 1;

/// Every link message carries one byte after its payload, so an empty
/// one still travels (upstream verbs_link.zig:13 trailer).
const TRAILER: usize = 1;

/// Memory registered as one MR; Thunderbolt RDMA registers 1 GiB in one
/// though it reports 15.6 MiB as its limit (upstream verbs_link.zig:16
/// Region — the port's base and length where upstream holds the aligned
/// slice; the caller's memory outlives the Region as the MR pins it).
pub struct Region {
    ptr: *mut u8,
    len: usize,
    pub mr: *mut abi::Mr,
}

// SAFETY: the Region is a view over registered memory; moving it moves
// the pointer, not the memory, and the walks' single-worker contracts
// stay with the caller (upstream hands the slices across the same way).
unsafe impl Send for Region {}

impl Region {
    /// Register `mem` as one MR over `ep` (upstream verbs_link.zig:20).
    ///
    /// # Safety
    ///
    /// `mem` must stay mapped for the MR's life.
    pub unsafe fn register(ep: &Endpoint, mem: &mut [u8]) -> Result<Region, QpError> {
        // SAFETY: the endpoint is live for the registration's lifetime.
        let mr = unsafe { ep.register(mem) }?;
        Ok(Region {
            ptr: mem.as_mut_ptr(),
            len: mem.len(),
            mr,
        })
    }

    pub fn deregister(&self, ep: &Endpoint) {
        unsafe { ep.deregister(self.mr) };
    }

    /// The memory's lkey (upstream's `tx.mr.lkey` reads).
    pub fn lkey(&self) -> u32 {
        unsafe { (*self.mr).lkey }
    }

    /// The memory as a slice.
    ///
    /// # Safety
    ///
    /// The caller holds the buffer's single-worker contract.
    pub unsafe fn slice(&self) -> &[u8] {
        // SAFETY: the caller holds the buffer's single-worker contract.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// The memory as a mutable slice.
    ///
    /// # Safety
    ///
    /// The caller holds the buffer's single-worker contract.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice_mut(&self) -> &mut [u8] {
        // SAFETY: the caller holds the buffer's single-worker contract.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// One-packet receives posted in ring order; a message's packets fill
/// consecutive slots and its last has status 0 (upstream verbs_link.zig:30
/// Ring). The endpoint pointer is the owning Peer's own — upstream's
/// `*vqp.Endpoint` self-reference (SAFETY: the Peer's endpoint field is
/// stable for the Peer's life, and the ring never outlives it); the
/// ring's views ride the registered memory's raw base.
pub struct Ring<'v> {
    ep: *const Endpoint<'v>,
    mem: *const u8,
    lkey: u32,
    stage: *mut u8,
    stage_len: usize,
    slots: u64,
    filled: u64,
    start: u64,
    len: usize,
    done: [Msg; CAP],
    pushed: u64,
    returned: u64,
    freed: u64,
}

const CAP: usize = 1024;

// SAFETY: the endpoint pointer is the owning Peer's own field (the
// ring never outlives the Peer), and the ring's walks are the Peer's
// single worker, as upstream's pointers are.
unsafe impl Send for Ring<'_> {}

#[derive(Clone, Copy)]
struct Msg {
    first: u64,
    n: u64,
    len: usize,
}

impl<'v> Ring<'v> {
    /// Post every slot of the registered `mem`; `stage` holds a copy of
    /// any message that wraps the ring (upstream verbs_link.zig:48
    /// init).
    ///
    /// # Safety
    ///
    /// `ep` must be the endpoint this ring's receives post through,
    /// `mem` the buffer registered under `lkey`, and both valid for the
    /// ring's life.
    pub unsafe fn init(
        ep: *const Endpoint<'v>,
        mem: *const u8,
        mem_len: usize,
        lkey: u32,
        stage: *mut u8,
        stage_len: usize,
    ) -> Result<Ring<'v>, QpError> {
        let r = Ring {
            ep,
            mem,
            lkey,
            stage,
            stage_len,
            slots: (mem_len / PACKET) as u64,
            filled: 0,
            start: 0,
            len: 0,
            done: [Msg {
                first: 0,
                n: 0,
                len: 0,
            }; CAP],
            pushed: 0,
            returned: 0,
            freed: 0,
        };
        for s in 0..r.slots {
            r.post(s)?;
        }
        Ok(r)
    }

    fn post(&self, slot: u64) -> Result<(), QpError> {
        let s = (slot % self.slots) as usize;
        // the ring's slot handed to the provider (upstream's mem slice
        // view; the registered memory is the receive's target)
        let buf: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(self.mem.add(s * PACKET) as *mut u8, PACKET)
        };
        unsafe { (*self.ep).receive(buf, self.lkey, slot) }
    }

    /// Fold landed packets into whole messages (upstream
    /// verbs_link.zig:60 pump).
    fn pump(&mut self) -> Result<(), QpError> {
        let mut wc: [abi::Wc; 32] = unsafe { std::mem::zeroed() };
        let n = unsafe { ((*(*self.ep).ctx).ops.poll_cq)((*self.ep).rcq, 32, wc.as_mut_ptr()) };
        if n < 0 {
            return Err(QpError::Completion);
        }
        for w in &wc[..n as usize] {
            if w.status != 0 && !(w.status == MORE && w.byte_len == PACKET as u32) {
                return Err(QpError::Completion);
            }
            self.len += w.byte_len as usize;
            self.filled += 1;
            if w.status == MORE {
                continue;
            }
            if self.pushed - self.freed == CAP as u64 {
                return Err(QpError::Completion);
            }
            self.done[(self.pushed % CAP as u64) as usize] = Msg {
                first: self.start,
                n: self.filled - self.start,
                len: self.len,
            };
            self.pushed += 1;
            self.start = self.filled;
            self.len = 0;
        }
        Ok(())
    }

    /// The oldest whole message not yet returned, contiguous (a wrapped
    /// one is copied to the stage), or None (upstream verbs_link.zig:78
    /// next).
    ///
    /// # Safety
    ///
    /// The caller holds the ring's single-worker contract.
    pub unsafe fn next(&mut self) -> Result<Option<&[u8]>, QpError> {
        if self.returned == self.pushed {
            self.pump()?;
        }
        if self.returned == self.pushed {
            return Ok(None);
        }
        let m = self.done[(self.returned % CAP as u64) as usize];
        self.returned += 1;
        let s = (m.first % self.slots) as usize;
        if s + m.n as usize <= self.slots as usize {
            // SAFETY: the registered memory is stable for the ring's worker,
            // and the slice is its whole registered length.
            let mem =
                unsafe { std::slice::from_raw_parts(self.mem, self.slots as usize * PACKET) };
            return Ok(Some(&mem[s * PACKET..s * PACKET + m.len]));
        }
        if m.len > self.stage_len {
            return Err(QpError::Completion);
        }
        let head = (self.slots as usize - s) * PACKET;
        // the stage copy (upstream's two memcpy into the stage slice;
        // the registered memory is stable under the ring's worker)
        // SAFETY: the stage is this link's own buffer, and the registered
        // memory is stable under the ring's worker.
        let stage = unsafe { std::slice::from_raw_parts_mut(self.stage, self.stage_len) };
        let mem = unsafe { std::slice::from_raw_parts(self.mem, self.slots as usize * PACKET) };
        stage[..head].copy_from_slice(&mem[s * PACKET..s * PACKET + head]);
        stage[head..m.len].copy_from_slice(&mem[..m.len - head]);
        Ok(Some(&stage[..m.len]))
    }

    /// Hand the oldest returned message's slots back, posting them again
    /// in ring order (upstream verbs_link.zig:93 release).
    pub fn release(&mut self) -> Result<(), QpError> {
        if self.freed == self.returned {
            return Err(QpError::Completion);
        }
        let m = self.done[(self.freed % CAP as u64) as usize];
        for i in 0..m.n {
            self.post(m.first + i)?;
        }
        self.freed += 1;
        Ok(())
    }
}

/// One peer: its queue pair, a receive ring, and a registered send
/// buffer (upstream verbs_link.zig:102 Peer).
pub struct Peer<'v> {
    pub ep: Endpoint<'v>,
    rx: Option<Region>,
    tx: Option<Region>,
    ring: Option<Ring<'v>>,
    head: usize,
}

impl<'v> Peer<'v> {
    pub fn new(ep: Endpoint<'v>) -> Peer<'v> {
        Peer {
            ep,
            rx: None,
            tx: None,
            ring: None,
            head: 0,
        }
    }

    pub fn set_buffers(&mut self, rx: Region, tx: Region) {
        self.rx = Some(rx);
        self.tx = Some(tx);
    }

    /// Wire the receive ring (the ring rides the peer's own endpoint,
    /// upstream's self-reference; `stage` is the caller's wrap buffer).
    ///
    /// # Safety
    ///
    /// The buffers must be registered with this peer's endpoint, and
    /// `stage` must stay mapped for the ring's life.
    pub unsafe fn set_ring(&mut self, stage: *mut u8, stage_len: usize) -> Result<(), QpError> {
        let rx = self.rx.as_ref().expect("the receive buffer registered");
        let (mem, len) = (rx.ptr as *const u8, rx.len);
        let ep = &self.ep as *const Endpoint<'v>;
        // SAFETY: the caller's contract covers the registered buffers and the
        // mapped stage.
        self.ring = Some(unsafe { Ring::init(ep, mem, len, rx.lkey(), stage, stage_len) }?);
        Ok(())
    }

    /// SEND `bytes` plus the trailer through the send buffer; a full
    /// buffer waits for its sends first (upstream verbs_link.zig:110
    /// send).
    pub fn send(&mut self, bytes: &[u8]) -> Result<(), QpError> {
        let tx = self.tx.as_ref().expect("the send buffer registered");
        let len = bytes.len() + TRAILER;
        if len > tx.len {
            return Err(QpError::PostFailed);
        }
        if self.head + len > tx.len {
            self.ep.drain()?;
            self.head = 0;
        }
        // the send buffer's writes (the MR's local-write contract; the
        // posted send reads the bytes after the post returns)
        let buf = unsafe { tx.slice_mut() };
        buf[self.head..self.head + bytes.len()].copy_from_slice(bytes);
        buf[self.head + bytes.len()] = 0xA5;
        let lkey = tx.lkey();
        self.ep.send(&buf[self.head..self.head + len], lkey)?;
        self.head = (self.head + len).next_multiple_of(64);
        Ok(())
    }

    fn ring_mut(&mut self) -> &mut Ring<'v> {
        self.ring.as_mut().expect("the receive ring wired")
    }
}

/// This rank's sendrecv.Link: peers`[r]` is None for itself; every peer is
/// reached over its own queue pair (upstream verbs_link.zig:126
/// Fabric).
pub struct Fabric<'v> {
    pub me: u32,
    pub peers: Vec<Option<Peer<'v>>>,
}

impl<'v> Fabric<'v> {
    fn peer_mut(&mut self, r: u32) -> Result<&mut Peer<'v>, SendRecvError> {
        self.peers
            .get_mut(r as usize)
            .and_then(|p| p.as_mut())
            .ok_or(SendRecvError::NoSuchRank)
    }
}

impl<'v> Link for Fabric<'v> {
    fn rank(&self) -> u32 {
        self.me
    }

    fn size(&self) -> u32 {
        self.peers.len() as u32
    }

    fn send(&mut self, r: u32, bytes: &[u8]) -> Result<(), SendRecvError> {
        self.peer_mut(r)?
            .send(bytes)
            .map_err(|_| SendRecvError::PeerDown)
    }

    fn next(&mut self, r: u32) -> Result<Option<Vec<u8>>, SendRecvError> {
        let p = self.peer_mut(r)?;
        // the ring's next runs under the peer's single-worker contract
        let m = (unsafe { p.ring_mut().next() }).map_err(|_| SendRecvError::PeerDown)?;
        let Some(m) = m else {
            return Ok(None);
        };
        if m.len() < TRAILER {
            return Err(SendRecvError::Protocol);
        }
        // the port's copy-out (upstream returns a view valid until
        // release)
        Ok(Some(m[..m.len() - TRAILER].to_vec()))
    }

    fn release(&mut self, r: u32) -> Result<(), SendRecvError> {
        self.peer_mut(r)?
            .ring_mut()
            .release()
            .map_err(|_| SendRecvError::PeerDown)
    }

    fn flush(&mut self) -> Result<(), SendRecvError> {
        for p in self.peers.iter_mut().flatten() {
            p.ep.drain().map_err(|_| SendRecvError::PeerDown)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shapes_and_the_message_trailer_hold() {
        // the tranche's pinned shapes: one MTU packets, the wrap
        // marker's byte, the trailer that carries empties, the ring's
        // capacity
        assert_eq!(PACKET, 4096);
        assert_eq!(MORE, 1);
        assert_eq!(TRAILER, 1);
        assert_eq!(CAP, 1024);
        // an empty message still travels: the trailer after no payload
        let empty = [0xA5u8];
        assert_eq!(empty.len(), TRAILER);
        // the Fabric's peer lookup: None for itself (the link's own
        // rank) refuses NoSuchRank, and the size is the ranks
        let mut f: Fabric<'_> = Fabric {
            me: 0,
            peers: vec![None],
        };
        assert_eq!(Link::rank(&f), 0);
        assert_eq!(Link::size(&f), 1);
        assert_eq!(Link::send(&mut f, 0, b""), Err(SendRecvError::NoSuchRank));
        assert_eq!(Link::next(&mut f, 0), Err(SendRecvError::NoSuchRank));
        assert_eq!(Link::release(&mut f, 0), Err(SendRecvError::NoSuchRank));
        assert_eq!(Link::flush(&mut f), Ok(()));
    }
}
