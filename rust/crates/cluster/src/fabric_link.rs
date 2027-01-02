//! The cluster on lead/zig-fabric's links: two-sided Thunderbolt
//! (`TwoSided`), or one-sided windows where writes exist (`Link`).
//!
//! Port of `zig/src/cluster/fabric_link.zig` (258 lines). Upstream hands
//! each Pipe/Channel a COPY of the endpoint pointer — the port carries
//! the same shape through the erased-pointer pattern (`*mut dyn Rdma`),
//! the channel's lockstep and the pipes' flag/credit walks implemented
//! against the Rdma trait exactly as fabric/collective.zig's.

use crate::barrier::{BarrierError, Words};
use crate::exchange::{Exchange, ExchangeError};
use crate::transport::{LinkId, Received, Transport, TransportError};
use crate::transport::Link as TLink;
use tensorfold_fabric::rdma::{LinkKind as FabricLinkKind, Rdma};
use tensorfold_fabric::words;

/// Where each part lives in every rank's registered window (the same
/// layout on every rank) (upstream fabric_link.zig:13 Layout).
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub ranks: u32,
    pub step_bytes: usize,
    pub message_bytes: usize,
    pub channel: usize,
    pub words: usize,
    pub pipes: usize,
    pub total: usize,
}

impl Layout {
    pub fn init(ranks: u32, step_bytes: usize, message_bytes: usize) -> Layout {
        let mut l = Layout {
            ranks,
            step_bytes,
            message_bytes,
            channel: 0,
            words: 0,
            pipes: 0,
            total: 0,
        };
        // upstream collective.zig:22's channel bytes and :163's pipe
        // bytes (the port inlines the formulas; the fabric's fns ride
        // the generic types)
        l.words = (2 * ranks as usize
            * (8 + step_bytes.div_ceil(64) * 64))
            .div_ceil(tensorfold_fabric::rdma::LAYOUT_ALIGN)
            * tensorfold_fabric::rdma::LAYOUT_ALIGN;
        l.pipes = l.words + (ranks as usize * 8).next_multiple_of(tensorfold_fabric::rdma::LAYOUT_ALIGN);
        l.total = l.pipes
            + ranks as usize
                * ranks as usize
                * ((64 + 2 * message_bytes.div_ceil(64) * 64)
                    .div_ceil(tensorfold_fabric::rdma::LAYOUT_ALIGN)
                    * tensorfold_fabric::rdma::LAYOUT_ALIGN);
        l
    }

    /// The pipe from `src` to `dst`: both ends use this base (flags and
    /// slots at dst, the credit word at src) (upstream fabric_link.zig:31
    /// pipe).
    fn pipe(&self, src: usize, dst: usize) -> usize {
        let pipe_bytes = (64 + 2 * self.message_bytes.div_ceil(64) * 64)
            .div_ceil(tensorfold_fabric::rdma::LAYOUT_ALIGN)
            * tensorfold_fabric::rdma::LAYOUT_ALIGN;
        self.pipes + (src * self.ranks as usize + dst) * pipe_bytes
    }
}

/// The channel's flag word: a step over a length (upstream
/// collective.zig:12 flagWord — the port's copy, the fabric's is private).
fn flag_word(step: u64, len: usize) -> u64 {
    ((step & 0xFFFF_FFFF) << 32) | (len as u64 & 0xFFFF_FFFF)
}

/// One rank's cluster plumbing over one fabric endpoint (upstream
/// fabric_link.zig:37 Link — the endpoint pointer is the erased
/// self-reference, upstream's copied `Rdma`).
pub struct Link {
    ep: *mut dyn Rdma,
    layout: Layout,
    step: u64,
    completed: u64,
    own: Vec<u8>,
    timeout_ns: u64,
    /// Each pipe's sent count (the out pipes) and received count (the in
    /// pipes), indexed by peer rank.
    out_sent: Vec<u64>,
    in_received: Vec<u64>,
    /// Messages waiting for a credit, so a send never blocks the
    /// membership loop.
    backlog: Vec<Vec<Vec<u8>>>,
}

// SAFETY: the endpoint pointer is the owner's (the toy cluster holds the
// fake fabric beside the links; the walks are the host's single worker).
unsafe impl Send for Link {}

impl Link {
    /// One rank's plumbing over `ep` (upstream fabric_link.zig:47 init —
    /// upstream's Zig takes the endpoint pointer bare; Rust marks the
    /// deref unsafe).
    ///
    /// # Safety
    ///
    /// `ep` must be a live endpoint the caller keeps beside this link.
    pub unsafe fn new(ep: *mut dyn Rdma, layout: Layout) -> Link {
        // Safety: the caller guarantees `ep` is live.
        let n = unsafe { (*ep).size() } as usize;
        Link {
            ep,
            layout,
            step: 0,
            completed: 0,
            own: Vec::new(),
            timeout_ns: 10 * 1_000_000_000,
            out_sent: vec![0; n],
            in_received: vec![0; n],
            backlog: (0..n).map(|_| Vec::new()).collect(),
        }
    }

    fn flag_at(&self, parity: u64, sender: u32) -> usize {
        self.layout.channel
            + (parity as usize * self.layout.ranks as usize + sender as usize) * 8
    }

    fn slot_at(&self, parity: u64, sender: u32) -> usize {
        self.layout.channel
            + (self.layout.ranks as usize * 8) * 2
            + (parity as usize * self.layout.ranks as usize + sender as usize)
                * self.layout.step_bytes
    }

    /// The exchange walk over the channel's window (upstream
    /// fabric_link.zig:95 exchangeFn through the fabric's Channel — the
    /// port's walk against the erased endpoint, the same lockstep).
    fn channel_exchange(
        &mut self,
        chunks: &[&[u8]],
        out: &mut [Vec<u8>],
    ) -> Result<(), ExchangeError> {
        let me = unsafe { (*self.ep).rank() } as usize;
        if self.completed != self.step {
            return Err(ExchangeError::Corrupt);
        }
        for c in chunks {
            if c.len() > self.layout.step_bytes {
                return Err(ExchangeError::TooLarge);
            }
        }
        self.step += 1;
        let step = self.step;
        let parity = step & 1;
        self.own = chunks[me].to_vec();
        for (i, c) in chunks.iter().enumerate() {
            if i == me {
                continue;
            }
            let p = i as u32;
            if !c.is_empty() {
                unsafe {
                    (*self.ep)
                        .write(p, self.slot_at(parity, me as u32), c)
                        .map_err(map_rdma)?;
                }
            }
            unsafe {
                (*self.ep)
                    .signal(
                        p,
                        self.flag_at(parity, me as u32),
                        flag_word(step, c.len()),
                    )
                    .map_err(map_rdma)?;
            }
        }
        let deadline = words::now_ns() + self.timeout_ns;
        for (i, o) in out.iter_mut().enumerate() {
            let p = i as u32;
            if i == me {
                *o = self.own.clone();
                continue;
            }
            let mut w = unsafe { (*self.ep).local(self.flag_at(parity, p)) };
            while w >> 32 != step & 0xFFFF_FFFF {
                if words::now_ns() > deadline {
                    return Err(ExchangeError::PeerTimeout);
                }
                std::hint::spin_loop();
                w = unsafe { (*self.ep).local(self.flag_at(parity, p)) };
            }
            let len = (w & 0xFFFF_FFFF) as usize;
            if len > self.layout.step_bytes {
                return Err(ExchangeError::Corrupt);
            }
            // the peer's slot's bytes are the registered window's (stable
            // for the channel's life; the view is copied out here)
            let window = unsafe { (*self.ep).window() };
            o.clear();
            o.extend_from_slice(&window[self.slot_at(parity, p)..][..len]);
        }
        unsafe { (*self.ep).flush().map_err(map_rdma)? };
        self.completed = step;
        Ok(())
    }

    /// The barrier's word post (upstream fabric_link.zig:103 post).
    fn barrier_post(&mut self, peer: u32, slot: u32, value: u64) -> Result<(), BarrierError> {
        let at = self.layout.words + slot as usize * 8;
        let me = unsafe { (*self.ep).rank() };
        if peer == me {
            // the local word's release store (upstream's atomicStore)
            let window = unsafe { (*self.ep).window() };
            let bytes = &window[at..at + 8];
            // the window's bytes are this rank's own; the store rides the
            // endpoint's shared window (the port's atomic cell over the
            // bytes)
            let cell = unsafe {
                &*(bytes.as_ptr() as *const std::sync::atomic::AtomicU64)
            };
            cell.store(value, std::sync::atomic::Ordering::Release);
            return Ok(());
        }
        unsafe { (*self.ep).signal(peer, at, value) }.map_err(|_| BarrierError::LinkDown)
    }

    /// The barrier's word load (upstream fabric_link.zig:113 load).
    fn barrier_load(&self, slot: u32) -> u64 {
        unsafe { (*self.ep).local(self.layout.words + slot as usize * 8) }
    }

    /// A pipe has room when the receiver released all but one of the
    /// sender's messages (two slots) (upstream fabric_link.zig:119 room).
    fn pipe_room(&self, out: usize, sent: u64) -> bool {
        let next = sent + 1;
        if next <= 2 {
            return true;
        }
        // the out pipe's credit word lives in this rank's own window at
        // pipe(me, peer) + 16 (upstream's Pipe.creditAt over the out
        // pipe; both ends share the base)
        let me = unsafe { (*self.ep).rank() } as usize;
        let credit_at = self.layout.pipe(me, out) + 16;
        unsafe { (*self.ep).local(credit_at) >= next - 2 }
    }

    /// The transport's send (upstream fabric_link.zig:124 send).
    fn transport_send(&mut self, link: LinkId, bytes: &[u8]) -> Result<(), TransportError> {
        let me = unsafe { (*self.ep).rank() } as usize;
        if link as usize >= self.out_sent.len() || link as usize == me {
            return Err(TransportError::LinkDown);
        }
        if bytes.len() > self.layout.message_bytes {
            return Err(TransportError::TooLarge);
        }
        let li = link as usize;
        if self.backlog[li].is_empty() && self.pipe_room(li, self.out_sent[li]) {
            let base = self.layout.pipe(me, link as usize);
            self.pipe_send(base, li as u32, bytes, li)?;
            return Ok(());
        }
        self.backlog[li].push(bytes.to_vec());
        Ok(())
    }

    /// One pipe's send walk (upstream's Pipe.send through the copied
    /// endpoint; the port's inline walk over the erased pointer).
    fn pipe_send(&mut self, base: usize, peer: u32, msg: &[u8], li: usize) -> Result<(), TransportError> {
        let slot_bytes = self.layout.message_bytes.next_multiple_of(64) * 2;
        let step = self.out_sent[li] + 1;
        let slot_at = base + 64 + ((step & 1) as usize) * slot_bytes;
        let flag_at = base + ((step & 1) * 8) as usize;
        if !msg.is_empty() {
            unsafe {
                (*self.ep)
                    .write(peer, slot_at, msg)
                    .map_err(|_| TransportError::LinkDown)?;
            }
        }
        unsafe {
            (*self.ep)
                .signal(peer, flag_at, flag_word(step, msg.len()))
                .map_err(|_| TransportError::LinkDown)?;
            (*self.ep).flush().map_err(|_| TransportError::LinkDown)?;
        }
        self.out_sent[li] = step;
        Ok(())
    }

    /// The backlog's flush (upstream fabric_link.zig:136 flush).
    fn flush(&mut self) {
        for li in 0..self.backlog.len() {
            while !self.backlog[li].is_empty()
                && self.pipe_room(li, self.out_sent[li])
            {
                let me = unsafe { (*self.ep).rank() } as usize;
                let base = self.layout.pipe(me, li);
                let msg = self.backlog[li].remove(0);
                if self.pipe_send(base, li as u32, &msg, li).is_err() {
                    return;
                }
            }
        }
    }

    /// The transport's recv (upstream fabric_link.zig:145 recv — the
    /// flag's sequence walk, the stale gate, the window's copy).
    fn transport_recv(&mut self, buf: &mut [u8]) -> Option<Received> {
        self.flush();
        let me = unsafe { (*self.ep).rank() } as usize;
        for i in 0..self.in_received.len() {
            if i == me {
                continue;
            }
            let next = self.in_received[i] + 1;
            // the pipe from peer i to me: the flags live at my window
            let base = self.layout.pipe(i, me);
            let flag_at = base + ((next & 1) * 8) as usize;
            let w = unsafe { (*self.ep).local(flag_at) };
            if w >> 32 != next & 0xFFFF_FFFF {
                continue;
            }
            let len = (w & 0xFFFF_FFFF) as usize;
            let slot_bytes = self.layout.message_bytes.next_multiple_of(64) * 2;
            let slot_at = base + 64 + ((next & 1) as usize) * slot_bytes;
            let window = unsafe { (*self.ep).window() };
            let msg = &window[slot_at..slot_at + len];
            if len > buf.len() {
                continue;
            }
            buf[..len].copy_from_slice(msg);
            // the credit's release (upstream's Pipe.release — the credit
            // word at the sender's base)
            // the credit word at the sender's base (upstream's
            // Pipe.release signals the sender's credit word)
            let credit_at = self.layout.pipe(me, i) + 16;
            unsafe { (*self.ep).signal(i as u32, credit_at, next).ok() };
            self.in_received[i] = next;
            return Some(Received {
                link: i as LinkId,
                len,
            });
        }
        None
    }
}

fn map_rdma(e: tensorfold_fabric::rdma::RdmaError) -> ExchangeError {
    match e {
        tensorfold_fabric::rdma::RdmaError::OutOfBounds
        | tensorfold_fabric::rdma::RdmaError::Unaligned => ExchangeError::Corrupt,
        _ => ExchangeError::PeerTimeout,
    }
}

impl Exchange for Link {
    fn rank(&self) -> u32 {
        unsafe { (*self.ep).rank() }
    }

    fn size(&self) -> u32 {
        unsafe { (*self.ep).size() }
    }

    fn exchange(
        &mut self,
        chunks: &[&[u8]],
        out: &mut [Vec<u8>],
    ) -> Result<(), ExchangeError> {
        self.channel_exchange(chunks, out)
    }
}

/// The barrier's words over the link (upstream fabric_link.zig:74
/// roundWords).
impl Words for Link {
    fn rank(&self) -> u32 {
        unsafe { (*self.ep).rank() }
    }

    fn size(&self) -> u32 {
        unsafe { (*self.ep).size() }
    }

    fn post(&mut self, peer: u32, slot: u32, value: u64) -> Result<(), BarrierError> {
        self.barrier_post(peer, slot, value)
    }

    fn load(&self, slot: u32) -> u64 {
        self.barrier_load(slot)
    }
}

impl Transport for Link {
    fn send(&mut self, link: LinkId, bytes: &[u8]) -> Result<(), TransportError> {
        self.transport_send(link, bytes)
    }

    fn recv(&mut self, buf: &mut [u8]) -> Option<Received> {
        self.transport_recv(buf)
    }

    fn links(&self, out: &mut [TLink]) -> usize {
        let ep = unsafe { &*self.ep };
        let mut k = 0usize;
        for i in 0..ep.size() {
            if i == ep.rank() || k == out.len() {
                continue;
            }
            let kind = match ep.link(i) {
                FabricLinkKind::Cx5 => crate::node::LinkKind::Cx5,
                FabricLinkKind::Nccl => crate::node::LinkKind::Cx7,
                _ => crate::node::LinkKind::Tb5,
            };
            out[k] = TLink {
                id: i as LinkId,
                up: true,
                kind,
                gbps: 80,
            };
            k += 1;
        }
        k
    }

    fn limit(&self) -> usize {
        self.layout.message_bytes
    }
}

/// Thunderbolt between Macs: SENDs only, so steps run on one two-sided
/// link and membership on another (its own QP) (upstream fabric_link.zig:179
/// TwoSided — the data and control links ride the erased-pointer pattern:
/// the exchange is built over the data link's raw address, the box lives
/// beside it and the Drop frees it).
pub struct TwoSided {
    data: *mut dyn tensorfold_fabric::sendrecv::Link,
    control: *mut dyn tensorfold_fabric::sendrecv::Link,
    x: tensorfold_fabric::sendrecv::Exchange<'static>,
    /// The largest control message (the membership's receive buffer).
    pub limit_bytes: usize,
}

impl TwoSided {
    pub fn new(
        data: Box<dyn tensorfold_fabric::sendrecv::Link>,
        control: Box<dyn tensorfold_fabric::sendrecv::Link>,
    ) -> TwoSided {
        let data_raw: *mut dyn tensorfold_fabric::sendrecv::Link = Box::into_raw(data);
        let control_raw: *mut dyn tensorfold_fabric::sendrecv::Link = Box::into_raw(control);
        // SAFETY: the boxes live beside the exchanges (the Drop below
        // frees them); the exchanges' lifetimes are erased, the walks
        // single-worker as upstream's are
        let x = unsafe {
            tensorfold_fabric::sendrecv::Exchange::init(&mut *data_raw)
        };
        TwoSided {
            data: data_raw,
            control: control_raw,
            x,
            limit_bytes: 1 << 20,
        }
    }

    /// Exchange steps; a step's lockstep is the round barrier, since a
    /// peer can be at most one step ahead (upstream fabric_link.zig:190
    /// steps).
    pub fn steps(&mut self) -> &mut dyn Exchange {
        self
    }
}

impl Drop for TwoSided {
    fn drop(&mut self) {
        unsafe {
            drop(Box::from_raw(self.data));
            drop(Box::from_raw(self.control));
        }
    }
}

impl Exchange for TwoSided {
    fn rank(&self) -> u32 {
        self.x.my_rank()
    }

    fn size(&self) -> u32 {
        self.x.ranks()
    }

    fn exchange(
        &mut self,
        chunks: &[&[u8]],
        out: &mut [Vec<u8>],
    ) -> Result<(), ExchangeError> {
        self.x
            .exchange(chunks, out)
            .map_err(|e| match e {
                tensorfold_fabric::sendrecv::SendRecvError::TooLarge => ExchangeError::TooLarge,
                tensorfold_fabric::sendrecv::SendRecvError::PeerTimeout
                | tensorfold_fabric::sendrecv::SendRecvError::PeerDown => ExchangeError::PeerTimeout,
                _ => ExchangeError::Corrupt,
            })
    }
}

impl Transport for TwoSided {
    fn send(&mut self, link: LinkId, bytes: &[u8]) -> Result<(), TransportError> {
        let control = unsafe { &mut *self.control };
        if link as usize >= control.size() as usize || link as usize == control.rank() as usize {
            return Err(TransportError::LinkDown);
        }
        if bytes.len() > self.limit_bytes {
            return Err(TransportError::TooLarge);
        }
        control.send(link as u32, bytes).map_err(|_| TransportError::LinkDown)
    }

    fn recv(&mut self, buf: &mut [u8]) -> Option<Received> {
        let control = unsafe { &mut *self.control };
        for p in 0..control.size() {
            if p == control.rank() {
                continue;
            }
            let msg = control.next(p).ok()??;
            let n = msg.len().min(buf.len());
            buf[..n].copy_from_slice(&msg[..n]);
            let _ = control.release(p);
            if n < msg.len() {
                continue;
            }
            return Some(Received { link: p as LinkId, len: n });
        }
        None
    }

    fn links(&self, out: &mut [TLink]) -> usize {
        let control = unsafe { &*self.control };
        let mut k = 0usize;
        for i in 0..control.size() {
            if i == control.rank() || k == out.len() {
                continue;
            }
            out[k] = TLink {
                id: i as LinkId,
                up: true,
                kind: crate::node::LinkKind::Tb5,
                gbps: 80,
            };
            k += 1;
        }
        k
    }

    fn limit(&self) -> usize {
        self.limit_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `zig/src/cluster/fabric_link_test.zig:17` test "a cluster's
    /// window layout is the same on every host: words, pipes and total at
    /// fixed offsets".
    #[test]
    fn a_clusters_window_layout_is_the_same_on_every_host_at_fixed_offsets() {
        let l = Layout::init(2, 4096, 64 << 10);
        assert_eq!(32768, l.words);
        assert_eq!(49152, l.pipes);
        assert_eq!(638976, l.total);
    }
}
