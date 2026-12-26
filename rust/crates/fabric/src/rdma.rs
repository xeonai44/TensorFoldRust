//! One-sided direct memory access between ranks' registered windows:
//! the interface every link implements.
//!
//! Port of `zig/src/fabric/rdma.zig` (98 lines). The Rust side keeps the
//! upstream vtable's shape as a trait — the ctx pointer disappears, and
//! the optional combined ops (`write2`, `write2_signal`, `deadline`)
//! become provided methods with the same one-message-when-the-link-can
//! defaults. The port's `page` is the host's page size.

/// The host's page size (upstream rdma.zig:5 page).
pub const PAGE: usize = 4096;

/// Window layouts align to this on every host, unlike `page`, so Mac and
/// Linux ranks place them at the same offsets (upstream rdma.zig:6
/// layout_align).
pub const LAYOUT_ALIGN: usize = 16384;

/// Which link a rank pair uses; the cost model prices each (upstream
/// rdma.zig:7 LinkKind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkKind {
    /// Same node: a copy within unified memory.
    Local,
    /// Mac to Mac over Thunderbolt 5: MCDMA emulates ordered window
    /// writes with two-sided receives and progress.
    Tb5,
    /// Mac to a CUDA host over MCDMA's ConnectX link.
    Cx5,
    /// CUDA to CUDA through NCCL on the hosts' ConnectX-7.
    Nccl,
}

/// What a window may be used for by peers, as an MR's access flags
/// (upstream rdma.zig:14 Access).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Access {
    pub remote_write: bool,
    pub remote_read: bool,
    pub remote_atomic: bool,
}

/// The walks' failures (upstream rdma.zig:16's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RdmaError {
    OutOfBounds,
    AccessDenied,
    Unaligned,
    PeerDown,
    NoSuchRank,
    Timeout,
    ClockUnavailable,
}

impl std::fmt::Display for RdmaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            RdmaError::OutOfBounds => "OutOfBounds",
            RdmaError::AccessDenied => "AccessDenied",
            RdmaError::Unaligned => "Unaligned",
            RdmaError::PeerDown => "PeerDown",
            RdmaError::NoSuchRank => "NoSuchRank",
            RdmaError::Timeout => "Timeout",
            RdmaError::ClockUnavailable => "ClockUnavailable",
        };
        write!(f, "{name}")
    }
}

/// One rank's endpoint. Writes to one peer land in posting order (RC);
/// writes to different peers are unordered (upstream rdma.zig:19 Rdma —
/// the port's trait; the ctx pointer disappears into `self`).
pub trait Rdma {
    fn rank(&self) -> u32;
    fn size(&self) -> u32;
    /// This rank's registered window; every rank's window has the same
    /// layout and length.
    fn window(&self) -> &[u8];
    /// Copy `bytes` into the peer's window at `offset`.
    fn write(&mut self, peer: u32, offset: usize, bytes: &[u8]) -> Result<(), RdmaError>;
    /// Store an aligned 64-bit word at the peer, after every earlier
    /// write to that peer.
    fn signal(&mut self, peer: u32, offset: usize, value: u64) -> Result<(), RdmaError>;
    /// Atomic fetch-and-add on an aligned 64-bit word at the peer;
    /// returns the old value.
    fn fetch_add(&mut self, peer: u32, offset: usize, add: u64) -> Result<u64, RdmaError>;
    /// Copy the peer's window at `offset` into `out`.
    fn read(&mut self, peer: u32, offset: usize, out: &mut [u8]) -> Result<(), RdmaError>;
    /// Return once every posted operation has completed at its target.
    fn flush(&mut self) -> Result<(), RdmaError>;
    fn link(&self, peer: u32) -> LinkKind;

    /// `head` then `body` as one contiguous write when the link can (one
    /// message instead of two); the default is two writes (upstream's
    /// optional `write2` slot).
    fn write2(
        &mut self,
        peer: u32,
        offset: usize,
        head: &[u8],
        body: &[u8],
    ) -> Result<(), RdmaError> {
        self.write(peer, offset, head)?;
        if !body.is_empty() {
            self.write(peer, offset + head.len(), body)?;
        }
        Ok(())
    }

    /// `write2` then `signal` as one message when the link can; the
    /// default is the two walks (upstream's optional `write2_signal`).
    fn write2_signal(
        &mut self,
        peer: u32,
        offset: usize,
        head: &[u8],
        body: &[u8],
        flag: usize,
        value: u64,
    ) -> Result<(), RdmaError> {
        self.write2(peer, offset, head, body)?;
        self.signal(peer, flag, value)
    }

    /// The deadline the link's progress thread honours, when it can
    /// (upstream's optional `deadline` slot; the default ignores it).
    fn set_deadline(&mut self, _deadline_ns: u64) {}

    /// An acquire load of a word in this rank's own window (where
    /// peers' signals land) (upstream rdma.zig:87 local).
    fn local(&self, offset: usize) -> u64 {
        let bytes = self.window();
        let at = &bytes[offset..offset + 8];
        let w = u64::from_le_bytes(at.try_into().expect("8 bytes"));
        std::sync::atomic::fence(Ordering::Acquire);
        w
    }
}

use std::sync::atomic::Ordering;
