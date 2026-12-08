//! Weight placement over one Metal device and its inference command
//! queue, with tracked immutable buffers.
//!
//! Port of `zig/src/families/qwen4/metal_storage.zig` (86 lines) over the
//! port's own `tensorfold-metal` types (upstream's comptime `metal` generic
//! has no reason to exist once the crate is a real dependency). The
//! inference command session (upstream's `metal.CommandSession`) is the
//! [`CommandSession`] trait until the engine session lands.

use crate::arena::Backend;
use tensorfold_metal::sync::{CommandBuffer, OwnedBlit};
use tensorfold_metal::{Buffer, Device, Queue};

/// The storage's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalStorageError {
    Qwen4DeviceContext,
    Qwen4StateRange,
    Qwen4CommandSessionMissing,
    Qwen4DeviceFailed,
}

impl std::fmt::Display for MetalStorageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MetalStorageError::Qwen4DeviceContext => "Qwen4DeviceContext",
            MetalStorageError::Qwen4StateRange => "Qwen4StateRange",
            MetalStorageError::Qwen4CommandSessionMissing => "Qwen4CommandSessionMissing",
            MetalStorageError::Qwen4DeviceFailed => "Qwen4DeviceFailed",
        })
    }
}

impl std::error::Error for MetalStorageError {}

/// The inference command session the storage may ride (upstream
/// `metal.CommandSession`): the engine's own encoder session.
pub trait CommandSession {
    /// Whether this session runs on `queue`.
    fn queue_matches(&self, queue: &Queue) -> bool;
    fn zero(&mut self, b: &Buffer, offset: usize, n: usize) -> Result<(), MetalStorageError>;
    fn copy(
        &mut self,
        to: &Buffer,
        to_offset: usize,
        from: &Buffer,
        from_offset: usize,
        n: usize,
    ) -> Result<(), MetalStorageError>;
    fn drain(&mut self) -> Result<(), MetalStorageError>;
}

/// The Metal-backed storage: one device, its queue, and optionally the
/// engine's command session (upstream metal_storage.zig:2 Backend).
pub struct MetalStorage {
    pub device: Device,
    pub queue: Queue,
    pub commands: Option<Box<dyn CommandSession>>,
}

impl MetalStorage {
    pub fn new(device: Device, queue: Queue) -> MetalStorage {
        MetalStorage {
            device,
            queue,
            commands: None,
        }
    }

    /// The device and queue agree (with the session, when one rides)
    /// (upstream metal_storage.zig:12 check).
    fn check(&self) -> Result<(), MetalStorageError> {
        if let Some(commands) = &self.commands {
            if !commands.queue_matches(&self.queue) {
                return Err(MetalStorageError::Qwen4DeviceContext);
            }
        }
        if !self.queue.device().same(&self.device) {
            return Err(MetalStorageError::Qwen4DeviceContext);
        }
        Ok(())
    }

    /// The buffer spans `n` bytes from `offset` (upstream
    /// metal_storage.zig:21 span).
    fn span(&self, b: &Buffer, offset: usize, n: usize) -> Result<(), MetalStorageError> {
        self.check()?;
        if !b.device().same(&self.device) {
            return Err(MetalStorageError::Qwen4DeviceContext);
        }
        if offset > b.len || n > b.len - offset {
            return Err(MetalStorageError::Qwen4StateRange);
        }
        Ok(())
    }

    /// Zero `n` bytes of `b` from `offset` (upstream metal_storage.zig:26
    /// zero).
    pub fn zero(&mut self, b: &Buffer, offset: usize, n: usize) -> Result<(), MetalStorageError> {
        self.span(b, offset, n)?;
        if n == 0 {
            return Ok(());
        }
        if let Some(commands) = self.commands.as_mut() {
            return commands.zero(b, offset, n);
        }
        let cb = CommandBuffer::from_queue(&self.queue);
        let e = OwnedBlit::blit(cb);
        e.fill(b, offset, n, 0);
        e.end();
        e.cb.commit();
        Ok(())
    }

    /// Copy `n` bytes between two buffers (upstream metal_storage.zig:38
    /// copy).
    pub fn copy(
        &mut self,
        to: &Buffer,
        to_offset: usize,
        from: &Buffer,
        from_offset: usize,
        n: usize,
    ) -> Result<(), MetalStorageError> {
        self.span(to, to_offset, n)?;
        self.span(from, from_offset, n)?;
        if n == 0 {
            return Ok(());
        }
        if let Some(commands) = self.commands.as_mut() {
            return commands.copy(to, to_offset, from, from_offset, n);
        }
        let cb = CommandBuffer::from_queue(&self.queue);
        let e = OwnedBlit::blit(cb);
        e.copy(from, from_offset, to, to_offset, n);
        e.end();
        e.cb.commit();
        Ok(())
    }

    /// A new shared buffer holding `bytes` (upstream metal_storage.zig:51
    /// upload).
    pub fn upload(&mut self, bytes: &[u8]) -> Result<Buffer, MetalStorageError> {
        self.check()?;
        Ok(self.device.buffer_with_data(bytes))
    }

    /// A staging upload then a session copy; the retained command buffer
    /// owns the staging buffer after its blit is encoded (upstream
    /// metal_storage.zig:58 write).
    pub fn write(
        &mut self,
        to: &Buffer,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), MetalStorageError> {
        self.span(to, offset, bytes.len())?;
        let Some(_) = &self.commands else {
            return Err(MetalStorageError::Qwen4CommandSessionMissing);
        };
        if bytes.is_empty() {
            return Ok(());
        }
        let staging = self.upload(bytes)?;
        let commands = self.commands.as_mut().expect("checked");
        commands.copy(to, offset, &staging, 0, bytes.len())
    }

    /// Waits for every queued command, then copies device bytes to the
    /// host (shared storage) (upstream metal_storage.zig:67 read).
    pub fn read(
        &mut self,
        from: &Buffer,
        offset: usize,
        out: &mut [u8],
    ) -> Result<(), MetalStorageError> {
        self.span(from, offset, out.len())?;
        self.drain()?;
        out.copy_from_slice(from.host_bytes(offset, out.len()));
        Ok(())
    }

    /// The port's buffers are reference-counted handles: dropping the caller's
    /// handle is upstream's `buffer.deinit()`.
    pub fn release(&mut self, buffer: Buffer) {
        drop(buffer);
    }

    /// Wait for every queued command (upstream metal_storage.zig:75
    /// drain).
    pub fn drain(&mut self) -> Result<(), MetalStorageError> {
        self.check()?;
        if let Some(commands) = self.commands.as_mut() {
            return commands.drain();
        }
        let cb = CommandBuffer::from_queue(&self.queue);
        cb.commit();
        cb.wait();
        if let Some(msg) = cb.failure() {
            eprintln!("metal storage drain failed: {msg}");
            return Err(MetalStorageError::Qwen4DeviceFailed);
        }
        Ok(())
    }
}

impl Backend for MetalStorage {
    type Buffer = Buffer;
    type Error = MetalStorageError;

    fn allocation_bytes(n: usize) -> u64 {
        n as u64
    }

    fn allocate(&mut self, n: usize) -> Buffer {
        self.device.buffer_with_len(n)
    }

    fn drain(&mut self) -> Result<(), Self::Error> {
        MetalStorage::drain(self)
    }

    fn release(&mut self, buffer: Buffer) {
        MetalStorage::release(self, buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;

    #[test]
    fn the_storage_places_and_reads_a_scratch_and_refuses_a_short_session() {
        // upstream carries no test in the file; the walk pins the backend
        // over a real Metal device (or skips on a headless machine)
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let mut storage = MetalStorage::new(gpu.device().clone(), gpu.queue());
        // the arena's borrow ends before the storage's direct calls
        let t = {
            let mut a = Arena::open(&mut storage, 4096, u64::MAX).unwrap();
            let t = a.take(2, 8, crate::arena::Kind::F32).unwrap();
            a.close().unwrap();
            t
        };
        // the zero and the read walk the same device
        MetalStorage::zero(&mut storage, &t.buffer, t.offset, 16).unwrap();
        let mut out = [1u8; 16];
        MetalStorage::read(&mut storage, &t.buffer, t.offset, &mut out).unwrap();
        assert_eq!(out, [0u8; 16]);
        // a write without a session refuses
        assert_eq!(
            MetalStorage::write(&mut storage, &t.buffer, t.offset, &[1, 2]),
            Err(MetalStorageError::Qwen4CommandSessionMissing)
        );
        // a range past the buffer refuses
        assert_eq!(
            MetalStorage::zero(&mut storage, &t.buffer, t.buffer.len, 1),
            Err(MetalStorageError::Qwen4StateRange)
        );
        // the upload holds its bytes
        let up = MetalStorage::upload(&mut storage, &[9, 8, 7]).unwrap();
        assert_eq!(up.host_bytes(0, 3), &[9, 8, 7]);
        // an in-process copy lands
        MetalStorage::copy(&mut storage, &t.buffer, t.offset, &up, 0, 3).unwrap();
        MetalStorage::drain(&mut storage).unwrap();
        let mut got = [0u8; 3];
        MetalStorage::read(&mut storage, &t.buffer, t.offset, &mut got).unwrap();
        assert_eq!(got, [9, 8, 7]);
    }
}
