//! The tensor-parallel communicator every backend implements: stream-ordered,
//! graph-capturable, rank-order sums.
//!
//! Port of `zig/src/fabric/tp/collective.zig` (136 lines).

use std::ffi::c_void;
use std::fmt;

/// A device (or host, in tests) address as the Zig ABI carries it.
///
/// Upstream: `collective.zig:4  pub const DevicePtr = cuda.abi.DevicePtr`.
pub type DevicePtr = u64;

/// A stream handle; `0` stands for upstream's `null` stream.
///
/// Upstream: `collective.zig:5  pub const Stream = cuda.abi.Stream`.
pub type Stream = usize;

/// The communicator's refusals (upstream collective.zig:7 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Aborted,
    NcclReductionRequired,
    NcclExchangeRequired,
    Unsupported,
    Invalid,
    PeerFailed,
    Timeout,
    BackendFailed,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::Aborted => "Aborted",
            Error::NcclReductionRequired => "NcclReductionRequired",
            Error::NcclExchangeRequired => "NcclExchangeRequired",
            Error::Unsupported => "Unsupported",
            Error::Invalid => "Invalid",
            Error::PeerFailed => "PeerFailed",
            Error::Timeout => "Timeout",
            Error::BackendFailed => "BackendFailed",
        })
    }
}

impl std::error::Error for Error {}

/// Element types the collectives move (`reduce` takes the float ones and the
/// 32/64-bit integers).
///
/// Upstream: `collective.zig:10  pub const DType`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum DType {
    #[default]
    U8 = 0,
    I32 = 1,
    I64 = 2,
    F16 = 3,
    Bf16 = 4,
    F32 = 5,
    F64 = 6,
}

impl DType {
    /// Upstream: `collective.zig:19  pub fn size`.
    pub fn size(self) -> usize {
        match self {
            DType::U8 => 1,
            DType::F16 | DType::Bf16 => 2,
            DType::I32 | DType::F32 => 4,
            DType::I64 | DType::F64 => 8,
        }
    }
}

/// Upstream: `collective.zig:30  pub const Op`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    #[default]
    Sum = 0,
    Max = 1,
    Min = 2,
}

/// Which implementation is behind a `Collective` (logs, bench labels).
///
/// Upstream: `collective.zig:32  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Nccl,
    Mailbox,
    Hybrid,
    Roce,
    Host,
    Device,
    Tcp,
    Group,
}

/// Upstream: `collective.zig:35  pub const Collective`.
#[derive(Clone, Copy)]
pub struct Collective {
    pub ptr: *mut c_void,
    pub vtable: &'static VTable,
}

// SAFETY: the vtable's callbacks are plain function pointers and `ptr` is
// the transport's own state, which upstream shares across rank threads the
// same way (host's atomics and TCP's locks make the calls thread-safe).
unsafe impl Send for Collective {}
// SAFETY: as above; `Collective` is a copyable handle and never owns `ptr`.
unsafe impl Sync for Collective {}

type RankFn = fn(*mut c_void) -> u32;
type AllReduceFn = fn(*mut c_void, DevicePtr, DevicePtr, usize, DType, Op, Stream) -> Result<(), Error>;
type AllGatherFn = fn(*mut c_void, DevicePtr, DevicePtr, usize, DType, Stream) -> Result<(), Error>;
type ExchangeFn = fn(*mut c_void, DevicePtr, DevicePtr, usize, DType, u32, Stream) -> Result<(), Error>;
type PeerFn = fn(*mut c_void, DevicePtr, usize, DType, u32, Stream) -> Result<(), Error>;
type BarrierFn = fn(*mut c_void) -> Result<(), Error>;
type AbortFn = fn(*mut c_void);
type AllGatherVFn =
    fn(*mut c_void, DevicePtr, DevicePtr, usize, DevicePtr, DType, Stream) -> Result<(), Error>;
type VarFitsFn = fn(*mut c_void, usize) -> bool;
type VarAgreedFn = fn(*mut c_void) -> Result<bool, Error>;

/// Upstream: `collective.zig:38  Collective.VTable`.
pub struct VTable {
    pub kind: Kind,
    pub rank: RankFn,
    pub world: RankFn,
    pub all_reduce: AllReduceFn,
    pub all_gather: AllGatherFn,
    pub exchange: ExchangeFn,
    pub send: PeerFn,
    pub recv: PeerFn,
    pub barrier: BarrierFn,
    pub check: BarrierFn,
    pub abort: AbortFn,
    pub all_gather_v: Option<AllGatherVFn>,
    pub var_fits: Option<VarFitsFn>,
    pub var_agreed: Option<VarAgreedFn>,
}

impl Collective {
    /// Upstream: `collective.zig:63  pub fn kind`.
    pub fn kind(self) -> Kind {
        self.vtable.kind
    }

    /// Upstream: `collective.zig:67  pub fn rank`.
    pub fn rank(self) -> u32 {
        (self.vtable.rank)(self.ptr)
    }

    /// Upstream: `collective.zig:71  pub fn world`.
    pub fn world(self) -> u32 {
        (self.vtable.world)(self.ptr)
    }

    /// Upstream: `collective.zig:75  pub fn allReduce`.
    pub fn all_reduce(
        self,
        src: DevicePtr,
        dst: DevicePtr,
        count: usize,
        t: DType,
        op: Op,
        stream: Stream,
    ) -> Result<(), Error> {
        (self.vtable.all_reduce)(self.ptr, src, dst, count, t, op, stream)
    }

    /// Upstream: `collective.zig:79  pub fn allGather`.
    pub fn all_gather(
        self,
        src: DevicePtr,
        dst: DevicePtr,
        count: usize,
        t: DType,
        stream: Stream,
    ) -> Result<(), Error> {
        (self.vtable.all_gather)(self.ptr, src, dst, count, t, stream)
    }

    /// Upstream: `collective.zig:83  pub fn allGatherV`.
    pub fn all_gather_v(
        self,
        src: DevicePtr,
        dst: DevicePtr,
        stride: usize,
        lens: DevicePtr,
        t: DType,
        stream: Stream,
    ) -> Result<(), Error> {
        if let Some(f) = self.vtable.all_gather_v {
            return f(self.ptr, src, dst, stride, lens, t, stream);
        }
        (self.vtable.all_gather)(self.ptr, src, dst, stride, t, stream)
    }

    /// Upstream: `collective.zig:90  pub fn varFits`.
    pub fn var_fits(self, bytes: usize) -> bool {
        match self.vtable.var_fits {
            Some(f) => f(self.ptr, bytes),
            None => false,
        }
    }

    /// Upstream: `collective.zig:96  pub fn varAgreed`.
    pub fn var_agreed(self) -> Result<bool, Error> {
        match self.vtable.var_agreed {
            Some(f) => f(self.ptr),
            None => Ok(false),
        }
    }

    /// Upstream: `collective.zig:101  pub fn exchange`.
    pub fn exchange(
        self,
        src: DevicePtr,
        dst: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        stream: Stream,
    ) -> Result<(), Error> {
        (self.vtable.exchange)(self.ptr, src, dst, count, t, peer, stream)
    }

    /// Upstream: `collective.zig:105  pub fn send`.
    pub fn send(
        self,
        buf: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        stream: Stream,
    ) -> Result<(), Error> {
        (self.vtable.send)(self.ptr, buf, count, t, peer, stream)
    }

    /// Upstream: `collective.zig:109  pub fn recv`.
    pub fn recv(
        self,
        buf: DevicePtr,
        count: usize,
        t: DType,
        peer: u32,
        stream: Stream,
    ) -> Result<(), Error> {
        (self.vtable.recv)(self.ptr, buf, count, t, peer, stream)
    }

    /// Upstream: `collective.zig:113  pub fn barrier`.
    pub fn barrier(self) -> Result<(), Error> {
        (self.vtable.barrier)(self.ptr)
    }

    /// Upstream: `collective.zig:117  pub fn check`.
    pub fn check(self) -> Result<(), Error> {
        (self.vtable.check)(self.ptr)
    }

    /// Upstream: `collective.zig:121  pub fn abort`.
    pub fn abort(self) {
        (self.vtable.abort)(self.ptr)
    }
}

/// Refuses a peer that is this rank or out of range.
///
/// Upstream: `collective.zig:126  pub fn checkPeer`.
pub fn check_peer(rank: u32, world: u32, peer: u32) -> Result<(), Error> {
    if peer == rank || peer >= world {
        return Err(Error::Invalid);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `collective.zig:132  test "dtype sizes"`.
    #[test]
    fn dtype_sizes() {
        assert_eq!(2, DType::Bf16.size());
        assert_eq!(8, DType::I64.size());
    }
}
