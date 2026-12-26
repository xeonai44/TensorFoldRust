//! Safe host-device seam for Qwen3.5's kept-state tests: virtual device
//! addresses, mockable pinned host buffers, buffered copies, a stream that
//! can stick, and the copy-source quarantine.
//!
//! Port of the `Mock` driver in `zig/src/families/qwen3_5/cuda_spares_test.zig`
//! (lines 15-79), `cuda/memory.zig`'s host buffer surface and
//! `cuda/copy_source.zig`'s `retainPinned`/`retained`/completion of a stream,
//! without FFI.

use std::cell::RefCell;
use std::rc::Rc;

/// One pinned host allocation: a virtual address, its byte length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostBuffer {
    pub ptr: u64,
    pub len: usize,
}

/// One device buffer: an address, a byte length and whether it is borrowed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceBuffer {
    pub ptr: u64,
    pub len: usize,
    pub borrowed: bool,
}

/// The copy/allocator refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostError {
    NotReady,
    Invalid,
}

impl std::fmt::Display for HostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HostError::NotReady => "NotReady",
            HostError::Invalid => "Invalid",
        })
    }
}

impl std::error::Error for HostError {}

/// One 2D copy: `height` rows of `width` bytes, source rows `src_pitch`
/// apart and destination rows `dst_pitch` apart (the source and destination
/// are plain addresses; the mock treats device and pinned host memory alike).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy2D {
    pub src: u64,
    pub src_pitch: usize,
    pub dst: u64,
    pub dst_pitch: usize,
    pub width: usize,
    pub height: usize,
}

/// The driver calls the kept-state host slices use.
pub trait Device {
    /// Allocates pinned host memory (`cuMemHostAlloc`).
    ///
    /// # Errors
    /// The mock's out-of-memory refusal.
    fn host_alloc(&self, len: usize) -> Result<HostBuffer, HostError>;
    /// Frees pinned host memory (`cuMemFreeHost`).
    fn host_free(&self, host: HostBuffer);
    /// Device-to-host copy on the stream.
    ///
    /// # Errors
    /// The mock's injected copy failure.
    fn copy_dtoh(&self, dst_host: u64, src_dev: u64, len: usize) -> Result<(), HostError>;
    /// Host-to-device copy on the stream.
    ///
    /// # Errors
    /// The mock's injected copy failure.
    fn copy_htod(&self, dst_dev: u64, src_host: u64, len: usize) -> Result<(), HostError>;
    /// Device-to-device copy on the stream.
    ///
    /// # Errors
    /// The mock's injected copy failure.
    fn copy_dtod(&self, dst_dev: u64, src_dev: u64, len: usize) -> Result<(), HostError>;
    /// 2D copy on the stream (pages of bf16 rows).
    ///
    /// # Errors
    /// The mock's injected copy failure.
    fn copy_2d(&self, m: &Copy2D) -> Result<(), HostError>;
    /// The driver's synchronize.
    ///
    /// # Errors
    /// `NotReady` while the mock's stream is stuck.
    fn sync(&self) -> Result<(), HostError>;
    /// Host-side memory read (the disk tier's direct copies; not a driver copy).
    ///
    /// # Errors
    /// `Invalid` for an unknown range.
    fn read_mem(&self, addr: u64, out: &mut [u8]) -> Result<(), HostError>;
    /// Host-side memory write (the disk tier's direct copies).
    ///
    /// # Errors
    /// `Invalid` for an unknown range.
    fn write_mem(&self, addr: u64, data: &[u8]) -> Result<(), HostError>;
}

/// The stuck stream's synchronize (`cuda.Stream.synchronize` ->
/// `copy_source.synchronizeStream`): on success every quarantined host
/// buffer of the same driver is freed.
///
/// # Errors
/// The driver's synchronize refusal (quarantine stays).
pub fn synchronize_stream(device: &Rc<dyn Device>) -> Result<(), HostError> {
    device.sync()?;
    drain_quarantine(device);
    Ok(())
}

/// A bare driver synchronize (a save's `d.synchronize()` fallback): no
/// quarantine drain.
///
/// # Errors
/// The driver's synchronize refusal.
pub fn synchronize_device(device: &dyn Device) -> Result<(), HostError> {
    device.sync()
}

thread_local! {
    static QUARANTINE: RefCell<Vec<(Rc<dyn Device>, HostBuffer)>> = const { RefCell::new(Vec::new()) };
}

/// A pinned buffer no wait proved free: quarantine counts it and frees it
/// after a later wait on its stream succeeds.
///
/// Upstream: `copy_source.zig:256  pub fn retainPinned`.
pub fn retain_pinned(device: Rc<dyn Device>, host: HostBuffer) {
    QUARANTINE.with(|q| q.borrow_mut().push((device, host)));
}

/// The quarantined buffers now (`copy_source.zig:271  pub fn retained`).
#[must_use]
pub fn retained() -> usize {
    QUARANTINE.with(|q| q.borrow().len())
}

fn drain_quarantine(device: &Rc<dyn Device>) {
    let drained: Vec<HostBuffer> = QUARANTINE.with(|q| {
        let mut q = q.borrow_mut();
        let mut out = Vec::new();
        let mut keep = Vec::new();
        for (d, h) in q.drain(..) {
            if Rc::ptr_eq(&d, device) {
                out.push(h);
            } else {
                keep.push((d, h));
            }
        }
        *q = keep;
        out
    });
    for h in drained {
        device.host_free(h);
    }
}

/// A copy/free result for a failed save: waits for the stream, then releases
/// the buffer to its spares or frees it; a stuck stream quarantines it.
///
/// Upstream: `cuda_reuse.zig:83  fn drainThenFree`.
pub fn drain_then_free(
    device: &Rc<dyn Device>,
    spares: Option<&mut crate::cuda_spares::Spares>,
    host: HostBuffer,
) {
    match synchronize_stream(device) {
        Ok(()) => crate::cuda_spares::release(spares, device.as_ref(), host),
        Err(_) => retain_pinned(device.clone(), host),
    }
}

/// A copy-free host error shared by the kept-state modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReuseError {
    NotAtMark,
    NotReady,
    KeptCacheFormat,
    BadReuse,
    NoStream,
    UnknownStream,
    KeptLost,
    KeptOnDevice,
    BadKeptRange,
    KeptWordsDiffer,
    Invalid,
}

impl std::fmt::Display for ReuseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ReuseError::NotAtMark => "NotAtMark",
            ReuseError::NotReady => "NotReady",
            ReuseError::KeptCacheFormat => "KeptCacheFormat",
            ReuseError::BadReuse => "BadReuse",
            ReuseError::NoStream => "NoStream",
            ReuseError::UnknownStream => "UnknownStream",
            ReuseError::KeptLost => "KeptLost",
            ReuseError::KeptOnDevice => "KeptOnDevice",
            ReuseError::BadKeptRange => "BadKeptRange",
            ReuseError::KeptWordsDiffer => "KeptWordsDiffer",
            ReuseError::Invalid => "Invalid",
        })
    }
}

impl std::error::Error for ReuseError {}

impl From<HostError> for ReuseError {
    fn from(e: HostError) -> ReuseError {
        match e {
            HostError::NotReady => ReuseError::NotReady,
            HostError::Invalid => ReuseError::Invalid,
        }
    }
}
