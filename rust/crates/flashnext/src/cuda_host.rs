//! The host device seam for FlashNext's CUDA sequence parts and carveout
//! tests: a safe virtual-device interface whose buffers are plain addresses
//! and whose allocator/fill/synchronize calls are mockable without FFI.

/// One device buffer: an address, a byte length and whether another owner
/// holds it (a carveout plane).
///
/// Upstream: `cuda.DeviceBuffer` as the host slices read it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceBuf {
    pub ptr: u64,
    pub len: usize,
    pub borrowed: bool,
}

/// The host device's refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceError {
    NotReady,
    Invalid,
}

impl std::fmt::Display for DeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DeviceError::NotReady => "NotReady",
            DeviceError::Invalid => "Invalid",
        })
    }
}

impl std::error::Error for DeviceError {}

/// The device calls the sequence parts, carveout and engine use.
pub trait Device {
    /// Allocates `len` bytes; a mock returns a fresh virtual address and can
    /// inject failures.
    ///
    /// # Errors
    /// The mock's refusal.
    fn alloc(&self, len: usize) -> Result<DeviceBuf, DeviceError>;
    /// Frees an owned buffer; a borrowed buffer is left alone.
    fn free(&self, buf: &mut DeviceBuf);
    /// Zero-fills `[ptr, ptr + len)`.
    ///
    /// # Errors
    /// The mock's refusal.
    fn fill8(&self, ptr: u64, len: usize, value: u8) -> Result<(), DeviceError>;
    /// Drains the stream.
    ///
    /// # Errors
    /// The mock's refusal.
    fn sync(&self) -> Result<(), DeviceError>;
}

/// Frees the buffer unless it is borrowed (upstream `DeviceBuffer.free`).
pub fn free_buf(device: &dyn Device, buf: &mut DeviceBuf) {
    if !buf.borrowed {
        device.free(buf);
    }
}

/// Clears a facade slice of buffers, freeing owned ones.
pub fn free_bufs(device: &dyn Device, bufs: &mut [DeviceBuf]) {
    for b in bufs {
        free_buf(device, b);
    }
}
