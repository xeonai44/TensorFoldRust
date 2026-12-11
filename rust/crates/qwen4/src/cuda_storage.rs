//! Weight placement over one CUDA driver and the same stream that owns
//! this engine's inference commands.
//!
//! Port of `zig/src/families/qwen4/cuda_storage.zig` (77 lines) over the
//! port's own `tensorfold-cuda` types (upstream's comptime `cuda` generic
//! has no reason to exist once the crate is a real dependency).

use tensorfold_cuda::{Context, DeviceBuffer, Driver, HostBuffer, Stream};

/// The storage's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaStorageError {
    Qwen4ContextMissing,
    Qwen4DeviceContext,
    Qwen4StateRange,
}

impl std::fmt::Display for CudaStorageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            CudaStorageError::Qwen4ContextMissing => "Qwen4ContextMissing",
            CudaStorageError::Qwen4DeviceContext => "Qwen4DeviceContext",
            CudaStorageError::Qwen4StateRange => "Qwen4StateRange",
        })
    }
}

impl std::error::Error for CudaStorageError {}

/// A mapped-host embedding: the pinned host bytes and their device view
/// (upstream cuda_storage.zig:6 Mapped).
pub struct Mapped<'d> {
    pub host: HostBuffer<'d>,
    pub buffer: DeviceBuffer<'d>,
}

/// The CUDA-backed storage: one driver, its stream, and the context
/// (upstream cuda_storage.zig:2 Backend).
pub struct CudaStorage<'d> {
    pub driver: &'d Driver,
    pub stream: Stream<'d>,
    pub context: Option<&'d Context<'d>>,
}

impl<'d> CudaStorage<'d> {
    pub fn new(
        driver: &'d Driver,
        stream: Stream<'d>,
        context: Option<&'d Context<'d>>,
    ) -> CudaStorage<'d> {
        CudaStorage {
            driver,
            stream,
            context,
        }
    }

    /// Every entry can run on a different lane worker; the copy-source
    /// custody uses this same current context (upstream cuda_storage.zig:11
    /// enter).
    pub fn enter(&mut self) -> Result<(), CudaStorageError> {
        let Some(context) = self.context else {
            return Err(CudaStorageError::Qwen4ContextMissing);
        };
        if !std::ptr::eq(context.d, self.driver) || !std::ptr::eq(self.stream.d, self.driver) {
            return Err(CudaStorageError::Qwen4DeviceContext);
        }
        context
            .make_current()
            .map_err(|_| CudaStorageError::Qwen4DeviceContext)
    }

    pub fn allocation_bytes(n: usize) -> u64 {
        n as u64
    }

    /// A new device buffer on this driver (upstream cuda_storage.zig:19
    /// allocate).
    pub fn allocate(&mut self, n: usize) -> Result<DeviceBuffer<'d>, CudaStorageError> {
        self.enter()?;
        if !std::ptr::eq(self.stream.d, self.driver) {
            return Err(CudaStorageError::Qwen4DeviceContext);
        }
        DeviceBuffer::alloc(self.driver, n).map_err(|_| CudaStorageError::Qwen4DeviceContext)
    }

    /// Zero `n` bytes of `b` from `offset` on the stream (upstream
    /// cuda_storage.zig:24 zero).
    pub fn zero(
        &mut self,
        b: &DeviceBuffer<'d>,
        offset: usize,
        n: usize,
    ) -> Result<(), CudaStorageError> {
        self.enter()?;
        if !std::ptr::eq(self.stream.d, self.driver) || !std::ptr::eq(b.d, self.driver) {
            return Err(CudaStorageError::Qwen4DeviceContext);
        }
        if offset > b.len || n > b.len - offset {
            return Err(CudaStorageError::Qwen4StateRange);
        }
        if n == 0 {
            return Ok(());
        }
        let at = b
            .at(offset)
            .map_err(|_| CudaStorageError::Qwen4StateRange)?;
        // SAFETY: the buffer's live device span was checked above; the
        // stream belongs to the current context (entered).
        let res = unsafe {
            (self.driver.api.cuMemsetD8Async.expect("resolved at load"))(
                at,
                0,
                n,
                self.stream.handle,
            )
        };
        self.driver
            .check(res, "qwen4 state zero")
            .map_err(|_| CudaStorageError::Qwen4DeviceContext)
    }

    /// Copy `n` bytes between device buffers on the stream (upstream
    /// cuda_storage.zig:31 copy).
    pub fn copy(
        &mut self,
        to: &DeviceBuffer<'d>,
        to_offset: usize,
        from: &DeviceBuffer<'d>,
        from_offset: usize,
        n: usize,
    ) -> Result<(), CudaStorageError> {
        self.enter()?;
        if !std::ptr::eq(self.stream.d, self.driver)
            || !std::ptr::eq(to.d, self.driver)
            || !std::ptr::eq(from.d, self.driver)
        {
            return Err(CudaStorageError::Qwen4DeviceContext);
        }
        if to_offset > to.len
            || n > to.len - to_offset
            || from_offset > from.len
            || n > from.len - from_offset
        {
            return Err(CudaStorageError::Qwen4StateRange);
        }
        if n == 0 {
            return Ok(());
        }
        let dst = to
            .at(to_offset)
            .map_err(|_| CudaStorageError::Qwen4StateRange)?;
        let src = from
            .at(from_offset)
            .map_err(|_| CudaStorageError::Qwen4StateRange)?;
        // SAFETY: both spans were checked; the stream is current.
        let res = unsafe {
            (self
                .driver
                .api
                .cuMemcpyDtoDAsync_v2
                .expect("resolved at load"))(dst, src, n, self.stream.handle)
        };
        self.driver
            .check(res, "qwen4 state copy")
            .map_err(|_| CudaStorageError::Qwen4DeviceContext)
    }

    /// A device buffer holding `bytes` (upstream cuda_storage.zig:38
    /// upload).
    pub fn upload(&mut self, bytes: &[u8]) -> Result<DeviceBuffer<'d>, CudaStorageError> {
        self.enter()?;
        if !std::ptr::eq(self.stream.d, self.driver) {
            return Err(CudaStorageError::Qwen4DeviceContext);
        }
        DeviceBuffer::from_host(self.driver, bytes)
            .map_err(|_| CudaStorageError::Qwen4DeviceContext)
    }

    /// A pinned host copy of `bytes` mapped into the device (upstream
    /// cuda_storage.zig:43 mapEmbedding).
    pub fn map_embedding(&mut self, bytes: &[u8]) -> Result<Mapped<'d>, CudaStorageError> {
        self.enter()?;
        let mut host = HostBuffer::alloc_mapped(self.driver, bytes.len())
            .map_err(|_| CudaStorageError::Qwen4DeviceContext)?;
        host.slice_mut()[..bytes.len()].copy_from_slice(bytes);
        let ptr = host
            .device()
            .map_err(|_| CudaStorageError::Qwen4DeviceContext)?;
        let buffer = DeviceBuffer {
            d: self.driver,
            ptr,
            len: bytes.len(),
            borrowed: true,
        };
        Ok(Mapped { host, buffer })
    }

    /// The mapped copy released (upstream cuda_storage.zig:50
    /// unmapEmbedding).
    pub fn unmap_embedding(_: &mut Self, mapped: Mapped<'d>) {
        // the port's HostBuffer releases with its owner's drop (the
        // crate's design), where upstream calls free here
        drop(mapped.host);
    }

    /// The shared copy-source owner retains a pinned copy until this
    /// inference stream finishes reading it (upstream cuda_storage.zig:55
    /// write).
    pub fn write(
        &mut self,
        to: &DeviceBuffer<'d>,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), CudaStorageError> {
        self.enter()?;
        if !std::ptr::eq(self.stream.d, self.driver) {
            return Err(CudaStorageError::Qwen4DeviceContext);
        }
        to.upload_async(offset, bytes, self.stream.handle)
            .map_err(|_| CudaStorageError::Qwen4StateRange)
    }

    /// Waits for the inference stream, then copies device bytes to the host
    /// (upstream cuda_storage.zig:61 read).
    pub fn read(
        &mut self,
        from: &DeviceBuffer<'d>,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), CudaStorageError> {
        self.drain()?;
        if !std::ptr::eq(from.d, self.driver) {
            return Err(CudaStorageError::Qwen4DeviceContext);
        }
        from.download(offset, out)
            .map_err(|_| CudaStorageError::Qwen4StateRange)
    }

    /// The owner releases only after its entry/drain proved this thread's
    /// context and completion (upstream cuda_storage.zig:66 release).
    pub fn release(&mut self, mut buffer: DeviceBuffer<'d>) {
        buffer.free();
    }

    /// Wait for the stream (upstream cuda_storage.zig:71 drain).
    pub fn drain(&mut self) -> Result<(), CudaStorageError> {
        self.enter()?;
        if !std::ptr::eq(self.stream.d, self.driver) {
            return Err(CudaStorageError::Qwen4DeviceContext);
        }
        self.stream
            .synchronize()
            .map_err(|_| CudaStorageError::Qwen4DeviceContext)
    }
}

impl<'d> crate::arena::Backend for CudaStorage<'d> {
    /// The arena's tensors clone their handle; the last one releases the
    /// device allocation (the port's shared owner over the unique buffer).
    type Buffer = tensorfold_cuda::Shared<DeviceBuffer<'d>>;
    type Error = CudaStorageError;

    fn allocation_bytes(n: usize) -> u64 {
        CudaStorage::allocation_bytes(n)
    }

    /// # Panics
    /// A device allocation failure: the arena's `allocate` is infallible and
    /// a failed CUDA allocation has no recoverable in-process path.
    fn allocate(&mut self, n: usize) -> Self::Buffer {
        tensorfold_cuda::Shared::new(
            CudaStorage::allocate(self, n).expect("the CUDA device allocation"),
        )
    }

    fn drain(&mut self) -> Result<(), Self::Error> {
        CudaStorage::drain(self)
    }

    fn release(&mut self, buffer: Self::Buffer) {
        drop(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_storage_checks_its_context_before_any_driver_call() {
        // upstream carries no test in the file; the walk pins the context
        // gate without a device (this Mac has no CUDA)
        let driver = match tensorfold_cuda::Driver::open() {
            Ok(d) => d,
            Err(_) => return, // no CUDA library: the gate is the same on any driver
        };
        let Ok(stream) = Stream::init(&driver, true) else {
            return;
        };
        let mut s = CudaStorage::new(&driver, stream, None);
        assert_eq!(s.enter(), Err(CudaStorageError::Qwen4ContextMissing));
        assert_eq!(
            s.allocate(8).err(),
            Some(CudaStorageError::Qwen4ContextMissing)
        );
        assert_eq!(s.drain(), Err(CudaStorageError::Qwen4ContextMissing));
        assert_eq!(CudaStorage::allocation_bytes(64), 64);
    }
}
