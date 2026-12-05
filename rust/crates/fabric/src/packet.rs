//! Typed full-span packets: the frame header's encode/decode, the
//! double-buffer slot layout, and the pair's send/receive/credit walk
//! over the transport.
//!
//! Port of `zig/src/fabric/packet.zig` (244 lines). Sender-owned double
//! buffers, with credit returned only after the receiver releases its
//! view.

use crate::rdma::Rdma;

/// The frame header's bytes (upstream packet.zig:5 header_bytes).
pub const HEADER_BYTES: usize = 64;
/// The slot stride's alignment (upstream packet.zig:6 alignment).
pub const ALIGNMENT: usize = 16384;

/// The packets' failures (upstream packet.zig:7's error set; the RDMA
/// errors ride the transport tranche).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketError {
    InvalidLayout,
    TooLarge,
    InvalidFrame,
    WrongVersion,
    WrongRank,
    WrongShape,
    Outstanding,
    Timeout,
    Stale,
    SequenceOverflow,
}

/// What a frame carries (upstream packet.zig:8 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    BootRows = 1,
    BootStageState = 2,
    BootTaps = 3,
    BootLogits = 4,
    BootKeep = 5,
    BootRelease = 6,
    BootStop = 7,
    Control = 8,
}

impl Kind {
    fn from_u16(v: u16) -> Option<Kind> {
        Some(match v {
            1 => Kind::BootRows,
            2 => Kind::BootStageState,
            3 => Kind::BootTaps,
            4 => Kind::BootLogits,
            5 => Kind::BootKeep,
            6 => Kind::BootRelease,
            7 => Kind::BootStop,
            8 => Kind::Control,
            _ => return None,
        })
    }
}

/// The payload's element type (upstream packet.zig:9 Dtype).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bf16 = 1,
    F32 = 2,
    U8 = 3,
    U32 = 4,
}

impl Dtype {
    /// One element's bytes (upstream packet.zig:16 bytes).
    pub fn bytes(self) -> usize {
        match self {
            Dtype::Bf16 => 2,
            Dtype::F32 | Dtype::U32 => 4,
            Dtype::U8 => 1,
        }
    }

    fn from_u16(v: u16) -> Option<Dtype> {
        Some(match v {
            1 => Dtype::Bf16,
            2 => Dtype::F32,
            3 => Dtype::U8,
            4 => Dtype::U32,
            _ => return None,
        })
    }
}

/// One typed full-span frame's header (upstream packet.zig:24 Frame).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub kind: Kind,
    pub dtype: Dtype,
    pub source: u32,
    pub destination: u32,
    pub round: u64,
    pub rows: u32,
    pub columns: u32,
    pub planes: u32,
    /// the sender's released steps from the destination: a credit riding
    /// the frame
    pub credit: u64,
}

impl Frame {
    /// The payload's bytes for rows×columns×planes at the dtype's width
    /// (upstream packet.zig:36 payloadBytes — an overflow refuses).
    pub fn payload_bytes(&self) -> Result<usize, PacketError> {
        let count = (self.rows as usize)
            .checked_mul(self.columns as usize)
            .ok_or(PacketError::WrongShape)?;
        let planes = count
            .checked_mul(self.planes as usize)
            .ok_or(PacketError::WrongShape)?;
        planes
            .checked_mul(self.dtype.bytes())
            .ok_or(PacketError::WrongShape)
    }

    /// The 64-byte header for `payload_bytes` of payload (upstream
    /// packet.zig:42 encode).
    pub fn encode(&self, payload_bytes: usize) -> Result<[u8; HEADER_BYTES], PacketError> {
        if self.payload_bytes()? != payload_bytes {
            return Err(PacketError::WrongShape);
        }
        let mut out = [0u8; HEADER_BYTES];
        out[0..4].copy_from_slice(b"TFP1");
        out[4..6].copy_from_slice(&1u16.to_le_bytes());
        out[6..8].copy_from_slice(&(HEADER_BYTES as u16).to_le_bytes());
        out[8..10].copy_from_slice(&(self.kind as u16).to_le_bytes());
        out[10..12].copy_from_slice(&(self.dtype as u16).to_le_bytes());
        out[12..16].copy_from_slice(&self.source.to_le_bytes());
        out[16..20].copy_from_slice(&self.destination.to_le_bytes());
        out[20..24].copy_from_slice(&self.rows.to_le_bytes());
        out[24..28].copy_from_slice(&self.columns.to_le_bytes());
        out[28..32].copy_from_slice(&self.planes.to_le_bytes());
        out[32..40].copy_from_slice(&self.round.to_le_bytes());
        out[40..48].copy_from_slice(&(payload_bytes as u64).to_le_bytes());
        out[48..56].copy_from_slice(&self.credit.to_le_bytes());
        Ok(out)
    }

    /// The frame from a header for `payload_bytes` of payload (upstream
    /// packet.zig:56 decode — the magic, the version, the header bytes,
    /// the tail's zeros, the kind/dtype ranges, both byte counts).
    pub fn decode(bytes: &[u8], payload_bytes: usize) -> Result<Frame, PacketError> {
        if bytes.len() != HEADER_BYTES
            || bytes[0..4] != *b"TFP1"
            || u16::from_le_bytes(bytes[6..8].try_into().expect("2 bytes")) != HEADER_BYTES as u16
        {
            return Err(PacketError::InvalidFrame);
        }
        if u16::from_le_bytes(bytes[4..6].try_into().expect("2 bytes")) != 1 {
            return Err(PacketError::WrongVersion);
        }
        if bytes[56..].iter().any(|&b| b != 0) {
            return Err(PacketError::InvalidFrame);
        }
        let kind = u16::from_le_bytes(bytes[8..10].try_into().expect("2 bytes"));
        let dtype = u16::from_le_bytes(bytes[10..12].try_into().expect("2 bytes"));
        let kind = Kind::from_u16(kind).ok_or(PacketError::InvalidFrame)?;
        let dtype = Dtype::from_u16(dtype).ok_or(PacketError::InvalidFrame)?;
        let frame = Frame {
            kind,
            dtype,
            source: u32::from_le_bytes(bytes[12..16].try_into().expect("4 bytes")),
            destination: u32::from_le_bytes(bytes[16..20].try_into().expect("4 bytes")),
            rows: u32::from_le_bytes(bytes[20..24].try_into().expect("4 bytes")),
            columns: u32::from_le_bytes(bytes[24..28].try_into().expect("4 bytes")),
            planes: u32::from_le_bytes(bytes[28..32].try_into().expect("4 bytes")),
            round: u64::from_le_bytes(bytes[32..40].try_into().expect("8 bytes")),
            credit: u64::from_le_bytes(bytes[48..56].try_into().expect("8 bytes")),
        };
        if u64::from_le_bytes(bytes[40..48].try_into().expect("8 bytes")) != payload_bytes as u64
            || frame.payload_bytes()? != payload_bytes
        {
            return Err(PacketError::WrongShape);
        }
        Ok(frame)
    }
}

/// The double buffers' geometry over `ranks` senders (upstream
/// packet.zig:89 Layout — a rank's 64-byte words, then two slots per
/// sender, each slot's bytes 64-aligned and the stride 16 KiB-aligned).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub ranks: u32,
    pub capacity: usize,
    pub stride: usize,
    pub total: usize,
}

impl Layout {
    pub fn init(ranks: u32, capacity: usize) -> Result<Layout, PacketError> {
        if ranks == 0 || ranks > 64 || capacity > u32::MAX as usize - HEADER_BYTES {
            return Err(PacketError::InvalidLayout);
        }
        let slot_bytes = (HEADER_BYTES + capacity).div_ceil(64) * 64;
        let stride = (64 + 2 * slot_bytes).div_ceil(ALIGNMENT) * ALIGNMENT;
        let total = (ranks as usize)
            .checked_mul(stride)
            .ok_or(PacketError::InvalidLayout)?;
        Ok(Layout {
            ranks,
            capacity,
            stride,
            total,
        })
    }

    /// A sender's base offset (upstream packet.zig:104 base).
    pub fn base(&self, sender: u32) -> usize {
        sender as usize * self.stride
    }

    /// One slot's bytes: the header and the payload, 64-aligned.
    pub fn slot_bytes(&self) -> usize {
        (HEADER_BYTES + self.capacity).div_ceil(64) * 64
    }

    /// A sender's step's slot offset — the double buffer's step & 1
    /// (upstream packet.zig:107 slot).
    pub fn slot(&self, sender: u32, step: u64) -> usize {
        self.base(sender) + 64 + (step & 1) as usize * self.slot_bytes()
    }
}

/// The payload after a receive, aliasing the registered window until
/// release (upstream packet.zig:95 Received).
pub struct Received<'p> {
    pub frame: Frame,
    pub payload: &'p [u8],
}

/// One peer pair's typed packet walk over the transport: send stages
/// header and payload then signals, receive waits for the flag and holds
/// the view until release returns the credit (upstream packet.zig:80
/// Peer; the port's `ep` rides the Rdma trait by value — the ctx pointer
/// gone).
pub struct Peer<'e, E: Rdma> {
    pub ep: &'e mut E,
    pub peer: u32,
    pub layout: Layout,
    sent: u64,
    received: u64,
    /// the peer's credit for our steps, as its frames carry it
    seen_credit: u64,
    held: bool,
    pub timeout_ns: u64,
    /// the last receive's wait for its flag
    pub wait_ns: u64,
    /// the largest gap between that wait's clock reads (this thread off
    /// the CPU)
    pub wait_gap_ns: u64,
}

impl<'e, E: Rdma> Peer<'e, E> {
    /// The pair's gates: the engine's ranks match the layout's, the peer
    /// is one of them but not us, and the window carries the whole
    /// layout (upstream packet.zig:105 init).
    pub fn init(ep: &'e mut E, peer: u32, layout: Layout) -> Result<Peer<'e, E>, PacketError> {
        if ep.size() != layout.ranks
            || peer >= ep.size()
            || peer == ep.rank()
            || ep.window().len() < layout.total
        {
            return Err(PacketError::InvalidLayout);
        }
        Ok(Peer {
            ep,
            peer,
            layout,
            sent: 0,
            received: 0,
            seen_credit: 0,
            held: false,
            timeout_ns: 10 * 1_000_000_000,
            wait_ns: 0,
            wait_gap_ns: 0,
        })
    }

    /// The step's successor, the count's ceiling refused (upstream
    /// packet.zig:111 next).
    fn next(step: u64) -> Result<u64, PacketError> {
        if step >= u32::MAX as u64 {
            return Err(PacketError::SequenceOverflow);
        }
        Ok(step + 1)
    }

    /// The walk's counters and the peer's flags, as the host reads them
    /// (upstream packet.zig:100 snapshot).
    pub fn snapshot(&self) -> Snapshot {
        let step = self.received + 1;
        Snapshot {
            sent: self.sent,
            received: self.received,
            expected: step,
            ready: self.ep.local(self.layout.base(self.peer) + ((step & 1) * 8) as usize),
            credit: self.ep.local(self.layout.base(self.peer) + 16),
            held: self.held,
        }
    }

    /// One full typed span; the sender stages header and payload
    /// separately, then signals after both writes (upstream packet.zig
    /// :125 send).
    pub fn send(&mut self, frame: Frame, payload: &[u8]) -> Result<(), PacketError> {
        self.stage(frame, payload)?;
        self.ep.flush().map_err(|_| PacketError::Timeout)
    }

    /// `send` without the flush: one write of header and payload, then
    /// the flag; the frame carries our released steps (upstream
    /// packet.zig:130 stage — the credit window's spin, the deadline).
    pub fn stage(&mut self, frame: Frame, payload: &[u8]) -> Result<(), PacketError> {
        if frame.source != self.ep.rank() || frame.destination != self.peer {
            return Err(PacketError::WrongRank);
        }
        if payload.len() > self.layout.capacity {
            return Err(PacketError::TooLarge);
        }
        let carried = Frame {
            credit: self.received,
            ..frame
        };
        let header = carried.encode(payload.len())?;
        let step = Self::next(self.sent)?;
        let began = std::time::Instant::now();
        while step > 2
            && self
                .ep
                .local(self.layout.base(self.peer) + 16)
                .max(self.seen_credit)
                < step - 2
        {
            if began.elapsed().as_nanos() as u64 > self.timeout_ns {
                return Err(PacketError::Timeout);
            }
            std::hint::spin_loop();
        }
        let slot = self.layout.slot(self.ep.rank(), step);
        let flag = self.layout.base(self.ep.rank()) + ((step & 1) * 8) as usize;
        let value = (step << 32) | (HEADER_BYTES + payload.len()) as u64;
        self.ep
            .write2_signal(self.peer, slot, &header, payload, flag, value)
            .map_err(|_| PacketError::Timeout)?;
        self.sent = step;
        Ok(())
    }

    /// The payload aliases the registered receive window and remains
    /// stable until release (upstream packet.zig:139 receive — the flag's
    /// sequence walk, the stale gate, the wait gap's largest read, the
    /// held view).
    pub fn receive(&mut self, timeout_ns: u64) -> Result<Received<'e>, PacketError> {
        if self.held {
            return Err(PacketError::Outstanding);
        }
        let step = Self::next(self.received)?;
        let began = std::time::Instant::now();
        let deadline = began + std::time::Duration::from_nanos(timeout_ns);
        let flag = self.layout.base(self.peer) + ((step & 1) * 8) as usize;
        let mut word = self.ep.local(flag);
        let mut prev = began;
        self.wait_gap_ns = 0;
        while word >> 32 != step {
            if word >> 32 > step {
                return Err(PacketError::Stale);
            }
            let now = std::time::Instant::now();
            self.wait_gap_ns = self.wait_gap_ns.max(now.duration_since(prev).as_nanos() as u64);
            prev = now;
            if now > deadline {
                return Err(PacketError::Timeout);
            }
            std::hint::spin_loop();
            word = self.ep.local(flag);
        }
        self.wait_ns = prev.elapsed().as_nanos() as u64;
        let len = (word & 0xFFFF_FFFF) as usize;
        if len < HEADER_BYTES || len - HEADER_BYTES > self.layout.capacity {
            return Err(PacketError::TooLarge);
        }
        let slot = self.layout.slot(self.peer, step);
        let bytes = &self.ep.window()[slot..slot + len];
        let frame = Frame::decode(&bytes[..HEADER_BYTES], len - HEADER_BYTES)?;
        if frame.source != self.peer || frame.destination != self.ep.rank() {
            return Err(PacketError::WrongRank);
        }
        self.seen_credit = self.seen_credit.max(frame.credit);
        self.held = true;
        // the window's bytes alias the registered receive window: the
        // view holds until release (upstream's contract)
        let payload: &'e [u8] = unsafe {
            std::slice::from_raw_parts(bytes[HEADER_BYTES..].as_ptr(), bytes.len() - HEADER_BYTES)
        };
        Ok(Received { frame, payload })
    }

    /// The view's release with the flush: the credit's signal (upstream
    /// packet.zig:167 release).
    pub fn release(&mut self) -> Result<(), PacketError> {
        self.unhold()?;
        self.ep.flush().map_err(|_| PacketError::Timeout)
    }

    /// `release` without the flush: the credit rides the next flush on
    /// the same link (upstream packet.zig:172 unhold).
    pub fn unhold(&mut self) -> Result<(), PacketError> {
        self.unhold_quiet()?;
        self.ep
            .signal(self.peer, self.layout.base(self.ep.rank()) + 16, self.received)
            .map_err(|_| PacketError::Timeout)
    }

    /// Release the view with no credit message: our next frame to this
    /// peer carries it (peers that always answer) (upstream packet.zig
    /// :177 unholdQuiet).
    pub fn unhold_quiet(&mut self) -> Result<(), PacketError> {
        if !self.held {
            return Err(PacketError::Outstanding);
        }
        self.received = Self::next(self.received)?;
        self.held = false;
        Ok(())
    }

    /// The producer's name for send (upstream packet.zig:184 post).
    pub fn post(&mut self, frame: Frame, payload: &[u8]) -> Result<(), PacketError> {
        self.send(frame, payload)
    }

    /// The decoder's name for receive (upstream packet.zig:187 wait).
    pub fn wait(&mut self, timeout_ns: u64) -> Result<Received<'e>, PacketError> {
        self.receive(timeout_ns)
    }

    /// The decoder's name for release (upstream packet.zig:190 done).
    pub fn done(&mut self) -> Result<(), PacketError> {
        self.release()
    }

    /// The pair's fence (upstream packet.zig:193 fence).
    pub fn fence(&mut self) -> Result<(), PacketError> {
        self.ep.flush().map_err(|_| PacketError::Timeout)
    }
}

/// The walk's counters (upstream packet.zig:100 Snapshot).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub sent: u64,
    pub received: u64,
    pub expected: u64,
    pub ready: u64,
    pub credit: u64,
    pub held: bool,
}

/// The producer's name for the pair (upstream packet.zig:197 Link).
pub type Link<'e, E> = Peer<'e, E>;

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn the_peer_walk_sends_releases_and_carries_credit() {
        // two ranks' endpoints over one fake fabric; the producer on
        // rank 0 sends boot frames to the decoder on rank 1
        use crate::fake::{Cluster, Mode};
        use std::sync::Arc;

        let layout = Layout::init(2, 4096).unwrap();
        // the windows carry the whole layout (the Peer's init gate)
        let cluster = Arc::new(Cluster::init(2, layout.total, Mode::Immediate, None));
        let mut producer = cluster.endpoint(0);
        let mut decoder = cluster.endpoint(1);
        let frame = Frame {
            kind: Kind::BootStageState,
            dtype: Dtype::Bf16,
            source: 0,
            destination: 1,
            round: 7,
            rows: 4,
            columns: 8,
            planes: 3,
            credit: 0,
        };
        let payload: Vec<u8> = (0..192).map(|i| (i * 3) as u8).collect();

        // the pairs live across the conversation: the producer's steps
        // and the decoder's credits ride the same Peer (upstream's Host
        // holds its Peers for the session)
        let mut from0 = Peer::init(&mut producer, 1, layout).unwrap();
        let mut from1 = Peer::init(&mut decoder, 0, layout).unwrap();

        // the first frame: the producer sends, the decoder receives and
        // releases (the credit rides the release's signal)
        from0.send(frame, &payload).unwrap();
        assert_eq!(from0.snapshot().sent, 1);
        let first = from1.wait(2_000_000_000).unwrap();
        assert_eq!(first.frame, frame);
        assert_eq!(first.payload, &payload[..]);
        // the view holds until release
        assert!(matches!(
            from1.receive(1000),
            Err(PacketError::Outstanding)
        ));
        from1.release().unwrap();

        // the second frame carries the first release's credit
        let frame2 = Frame { round: 8, ..frame };
        from0.post(frame2, &payload).unwrap();
        assert_eq!(from0.snapshot().sent, 2);
        // the producer's own credit: the decoder's release landed in its
        // flag word, read through the producer's stage walk
        let second = from1.wait(2_000_000_000).unwrap();
        assert_eq!(second.frame.round, 8);
        assert_eq!(second.payload, &payload[..]);
        from1.done().unwrap();
        from0.fence().unwrap();
    }

    #[test]
    fn the_layout_sits_ranks_in_aligned_strides() {
        // upstream Layout's arithmetic: a rank's 64 words, two slots
        // 64-aligned each, the stride 16 KiB-aligned
        let l = Layout::init(2, 1000).unwrap();
        let slot_bytes = (HEADER_BYTES + 1000).div_ceil(64) * 64;
        let stride = (64 + 2 * slot_bytes).div_ceil(ALIGNMENT) * ALIGNMENT;
        assert!(l.slot_bytes() * 2 + 64 <= l.stride);
        assert_eq!(l.stride, stride);
        assert_eq!(l.total, 2 * stride);
        assert_eq!(l.base(1), stride);
        // the double buffer: step 0 and 1 land in different slots
        assert_ne!(l.slot(0, 0), l.slot(0, 1));
        assert_eq!(l.slot(0, 2), l.slot(0, 0)); // the buffers alternate
        // the gates
        assert_eq!(Layout::init(0, 1000), Err(PacketError::InvalidLayout));
        assert_eq!(Layout::init(65, 1000), Err(PacketError::InvalidLayout));
    }
}
