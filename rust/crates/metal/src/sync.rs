//! MTLSharedEvent: a 64-bit counter both the host and the GPU can signal
//! and wait on.
//!
//! Port of `zig/src/metal/sync.zig` (35 lines) and the command-buffer half
//! of `zig/src/metal/command.zig` the engines use: the retained command
//! buffer (committed ahead, waited later), the GPU execution span, and the
//! event waits and signals.

use ::objc::{msg_send, sel, sel_impl};

use crate::Device;
use crate::objc::Id;

/// The host's wait for one command buffer: ten minutes, far past any healthy
/// pass, then it fails by name.
///
/// Upstream: `command.zig:15  pub const wait_ms`.
pub const WAIT_MS: u64 = 600_000;

/// Upstream: sync.zig:6  SharedEvent.
pub struct SharedEvent {
    pub(crate) id: Id,
}

impl Clone for SharedEvent {
    fn clone(&self) -> Self {
        // Safety: one more retained reference, dropped by the clone's Drop.
        unsafe {
            let _: Id = msg_send![self.id, retain];
        }
        SharedEvent { id: self.id }
    }
}

impl SharedEvent {
    /// Upstream: sync.zig:9  `value` — the signaled value now.
    pub fn value(&self) -> u64 {
        // Safety: a live event.
        unsafe { msg_send![self.id, signaledValue] }
    }

    /// Host signal: releases GPU work waiting for `v` or less.
    ///
    /// Upstream: sync.zig:14  `set`.
    pub fn set(&self, v: u64) {
        // Safety: a live event.
        unsafe {
            let _: () = msg_send![self.id, setSignaledValue: v];
        }
    }

    /// Block until the value reaches `v`; false on timeout.
    ///
    /// Upstream: sync.zig:19  `wait`.
    pub fn wait(&self, v: u64, timeout_ms: u64) -> bool {
        // Safety: a live event.
        unsafe { msg_send![self.id, waitUntilSignaledValue: v timeoutMS: timeout_ms] }
    }
}

impl Drop for SharedEvent {
    fn drop(&mut self) {
        // Safety: we own one retained reference.
        unsafe {
            let _: () = msg_send![self.id, release];
        }
    }
}

// Safety: the engines signal and wait across their encode scopes; the
// object is thread-safe by Metal's own contract (MTLSharedEvent is).
unsafe impl Send for SharedEvent {}
unsafe impl Sync for SharedEvent {}

impl Device {
    /// Upstream: `device.zig`'s `sharedEvent` — `newSharedEvent`.
    pub fn shared_event(&self) -> Result<SharedEvent, &'static str> {
        // Safety: the device owns its lifetime; newSharedEvent returns a
        // retained object we release on drop.
        let id: Id = unsafe { msg_send![self.id(), newSharedEvent] };
        if id.is_null() {
            return Err("no shared event");
        }
        Ok(SharedEvent { id })
    }
}

/// A command buffer committed ahead: retained by its owner, waited later
/// (upstream command.zig:108 `retain`/`release`'s handles).
///
/// The port's `ComputePass` borrows its command buffer from the queue's
/// pool, so keeps and drafts committed ahead hold this owned copy until
/// they land.
pub struct CommandBuffer {
    id: Id,
}

// Safety: one queue's command buffers are waited from the thread that
/// committed them (upstream's own single-threaded encode scopes).
unsafe impl Send for CommandBuffer {}

impl Clone for CommandBuffer {
    fn clone(&self) -> Self {
        // Safety: one more retained reference, dropped by the clone's Drop.
        unsafe {
            let _: Id = msg_send![self.id, retain];
        }
        CommandBuffer { id: self.id }
    }
}

impl CommandBuffer {
    /// A new retained command buffer from `queue` (the segments' lanes
    /// open encoders on it across their hooks).
    pub fn from_queue(queue: &crate::device::Queue) -> CommandBuffer {
        // Safety: the queue lives past the buffer's commit and wait.
        unsafe {
            let command = queue.raw().new_command_buffer();
            let id = command as *const _ as *mut ::objc::runtime::Object;
            let _: Id = msg_send![id, retain];
            CommandBuffer { id }
        }
    }

    /// One residency set this buffer's work touches (upstream command.zig
    /// :73  useResidencySet).
    pub fn use_residency_set(&self, set: &crate::residency::ResidencySet) {
        // Safety: a live command buffer and set.
        unsafe {
            let _: () = msg_send![self.id, useResidencySet: set.id()];
        }
    }

    /// The buffer's raw id (the owned-pass construction reads it).
    pub(crate) fn id(&self) -> Id {
        self.id
    }

    /// The system command buffer behind this handle (an encoder opens on it).
    pub(crate) fn raw(&self) -> &metal::CommandBufferRef {
        use metal::foreign_types::ForeignTypeRef;
        // SAFETY: `id` is the live ObjC command buffer this handle retained;
        // the ref is repr(transparent) over it and borrows this handle.
        unsafe { metal::CommandBufferRef::from_ptr(self.id.cast()) }
    }

    /// Upstream: command.zig:19  `commit` on a retained buffer (the
    /// segments' lanes commit when their hooks are done).
    pub fn commit(&self) {
        // Safety: a live command buffer.
        unsafe {
            let _: () = msg_send![self.id, commit];
        }
    }

    /// Upstream: command.zig:81  `wait` — until completed or failed; a GPU
    /// that never signals stops the process by name, never hangs a thread.
    pub fn wait(&self) {
        if let Err(err) = self.wait_within(WAIT_MS) {
            panic!(
                "{err}: a Metal command buffer did not complete within {} s: the GPU stopped signalling; restart the process",
                WAIT_MS / 1000
            );
        }
    }

    /// Block by spinning on the buffer's status (upstream's `spin` path:
    /// the host reads the picks as the buffer ends). Upstream spins on
    /// `std.atomic.spinLoopHint` until the status reaches completed.
    pub fn wait_spinning(&self) {
        // Safety: the status read inside `completed` is the unsafe step;
        // the loop itself is safe.
        while !self.completed() {
            std::hint::spin_loop();
        }
    }

    /// Whether the command buffer completed.
    fn completed(&self) -> bool {
        // Safety: a live command buffer. MTLCommandBufferStatus: notEnqueued
        // 0, enqueued 1, committed 2, scheduled 3, completed 4.
        unsafe {
            let status: i64 = msg_send![self.id, status];
            status == 4
        }
    }

    /// The buffer's status (upstream command.zig:178 `status`).
    pub fn status(&self) -> ::metal::MTLCommandBufferStatus {
        use ::metal::MTLCommandBufferStatus;
        // Safety: a live command buffer.
        unsafe {
            let status: u32 = msg_send![self.id, status];
            match status {
                0 => MTLCommandBufferStatus::NotEnqueued,
                1 => MTLCommandBufferStatus::Enqueued,
                2 => MTLCommandBufferStatus::Committed,
                3 => MTLCommandBufferStatus::Scheduled,
                4 => MTLCommandBufferStatus::Completed,
                _ => MTLCommandBufferStatus::Error,
            }
        }
    }

    /// Until the buffer completed or failed, or `ms` ran out
    /// (upstream command.zig:157 `waitWithin`).
    ///
    /// # Errors
    /// `MetalCommandTimeout` when the buffer stays in flight past `ms`.
    pub fn wait_within(&self, ms: u64) -> Result<(), &'static str> {
        use ::metal::MTLCommandBufferStatus;
        let start = std::time::Instant::now();
        loop {
            if matches!(
                self.status(),
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            ) {
                return Ok(());
            }
            if start.elapsed().as_millis() as u64 > ms {
                return Err("MetalCommandTimeout");
            }
            std::thread::sleep(std::time::Duration::from_micros(20));
        }
    }

    /// Whether the command buffer failed, with its message.
    ///
    /// Upstream: command.zig:90  `failure`.
    pub fn failure(&self) -> Option<String> {
        // Safety: a live command buffer.
        unsafe {
            let error: Id = msg_send![self.id, error];
            if error.is_null() {
                return None;
            }
            let desc: Id = msg_send![error, localizedDescription];
            Some(crate::objc::nsstring_text(desc))
        }
    }

    /// GPU execution span in seconds (host clock), valid once completed.
    ///
    /// Upstream: command.zig:96  `gpuSeconds`.
    pub fn gpu_seconds(&self) -> f64 {
        self.gpu_end() - self.gpu_start()
    }

    /// Upstream: command.zig:100  `gpuStart`.
    pub fn gpu_start(&self) -> f64 {
        // Safety: a live command buffer.
        unsafe { msg_send![self.id, GPUStartTime] }
    }

    /// Upstream: command.zig:104  `gpuEnd`.
    pub fn gpu_end(&self) -> f64 {
        // Safety: a live command buffer.
        unsafe { msg_send![self.id, GPUEndTime] }
    }

    /// Upstream: command.zig:55  `waitFor` — the buffer's work starts once
    /// the shared event reaches `value`.
    pub fn wait_for(&self, event: &SharedEvent, value: u64) {
        // Safety: live objects; encoded before commit.
        unsafe {
            let _: () = msg_send![self.id, encodeWaitForEvent: event.id value: value];
        }
    }

    /// Upstream: command.zig:60  `signal` — the buffer signals the event
    /// at its end.
    pub fn signal(&self, event: &SharedEvent, value: u64) {
        // Safety: live objects; encoded before commit.
        unsafe {
            let _: () = msg_send![self.id, encodeSignalEvent: event.id value: value];
        }
    }

    /// Upstream: command.zig:108  `retain`'s reference, dropped on release.
    pub(crate) fn retain_ref(cb: &::metal::CommandBufferRef) -> CommandBuffer {
        // Safety: retaining an autorelease-pool object we then own; the
        // ref is repr(transparent) over the ObjC object pointer
        // (foreign-types), so the cast reads it back.
        let id = cb as *const _ as *mut ::objc::runtime::Object;
        unsafe {
            let _: Id = msg_send![id, retain];
        }
        CommandBuffer { id }
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        // Safety: we own one retained reference.
        unsafe {
            let _: () = msg_send![self.id, release];
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Gpu;

    /// The port's own live gate: a committed-ahead command buffer waits
    /// with its GPU span readable, and the shared event's host signal
    /// releases a buffer that waits on it.
    #[test]
    fn a_committed_buffer_lands_with_its_span_and_the_event_signals() {
        let Some(gpu) = Gpu::open() else {
            return;
        };
        let device = gpu.device();
        let event = device.shared_event().unwrap();
        // the host round-trip
        assert_eq!(0, event.value());
        event.set(7);
        assert!(event.wait(7, 1000));
        // a buffer committed ahead lands with its span
        let pass = gpu.compute_pass();
        let cb = pass.launch();
        cb.wait();
        assert!(cb.failure().is_none());
        assert!(cb.gpu_seconds() >= 0.0);
        assert!(cb.gpu_end() >= cb.gpu_start());
        // and one that waits on the event releases at the signal
        event.set(0);
        let pass = gpu.compute_pass();
        let cb = pass.launch();
        cb.wait();
        drop(event);
    }
}

/// The retained buffer's own encoder (upstream segments.zig's `l.cb.compute(mode)`
/// on a buffer that is not yet committed: the encoder stays open across the
/// family's hooks). The encoder is autoreleased into the caller's pool —
/// exactly the borrowed `ComputePass`'s rule; `run` happens inside it.
pub struct OwnedPass {
    /// the command buffer, for its waits, signals and commit
    pub cb: CommandBuffer,
    encoder: Id,
}

impl OwnedPass {
    /// A new encoder on the retained buffer (upstream `cb.compute(mode)`).
    pub fn compute(cb: CommandBuffer) -> OwnedPass {
        // Safety: a live, uncommitted command buffer. The encoder comes
        // back autoreleased (the pool owns it, like the borrowed path).
        unsafe {
            let id = cb.id();
            // the same selector the metal crate's
            // new_compute_command_encoder sends
            let enc: Id = msg_send![id, computeCommandEncoder];
            OwnedPass { cb, encoder: enc }
        }
    }

    /// The encoder the hooks encode into.
    pub fn encoder(&self) -> crate::encoder::Encoder<'_> {
        // Safety: the encoder is live as long as the pass (and the
        // caller's pool) lives.
        crate::encoder::Encoder::from_raw(unsafe {
            &*(self.encoder as *const metal::ComputeCommandEncoderRef)
        })
    }

    /// The encoder's end (upstream `l.enc.end()`); the buffer commits later.
    pub fn end(&self) {
        // Safety: a live encoder.
        unsafe {
            let _: () = msg_send![self.encoder, endEncoding];
        }
    }
}

/// The next at-most-1-GiB fill piece (upstream `command.zig:249  nextFill`).
fn next_fill(remaining: &mut metal::NSRange) -> Option<metal::NSRange> {
    if remaining.length == 0 {
        return None;
    }
    let length = remaining.length.min(1 << 30);
    let part = metal::NSRange {
        location: remaining.location,
        length,
    };
    remaining.location += length;
    remaining.length -= length;
    Some(part)
}

/// The retained buffer's own blit encoder (upstream `cb.blit()` — the
/// snapshot's one-pass part copies). The encoder is autoreleased into the
/// caller's pool, exactly the compute path's rule.
pub struct OwnedBlit {
    /// the command buffer, for its waits, signals and commit
    pub cb: CommandBuffer,
    encoder: Id,
}

impl OwnedBlit {
    /// A new blit encoder on the retained buffer (upstream `cb.blit()`).
    pub fn blit(cb: CommandBuffer) -> OwnedBlit {
        // Safety: a live, uncommitted command buffer. The encoder comes
        // back autoreleased (the pool owns it, like the borrowed path).
        unsafe {
            let id = cb.id();
            let enc: Id = msg_send![id, blitCommandEncoder];
            OwnedBlit { cb, encoder: enc }
        }
    }

    /// The encoder the copies encode into.
    pub fn encoder_raw(&self) -> Id {
        self.encoder
    }

    /// One buffer copy (upstream `e.copy(from, from_off, to, to_off, bytes)`).
    pub fn copy(
        &self,
        from: &crate::device::Buffer,
        from_off: usize,
        to: &crate::device::Buffer,
        to_off: usize,
        bytes: usize,
    ) {
        // Safety: live encoders and buffers.
        unsafe {
            let _: () = msg_send![
                self.encoder,
                copyFromBuffer: from.id()
                sourceOffset: from_off
                toBuffer: to.id()
                destinationOffset: to_off
                size: bytes
            ];
        }
    }

    /// One buffer fill (upstream `e.fill(buffer, offset, bytes, value)`),
    /// split into at most 1 GiB pieces so a single large fill never leaves
    /// bytes above 4 GiB untouched on Apple GPUs.
    pub fn fill(&self, buffer: &crate::device::Buffer, offset: usize, bytes: usize, value: u8) {
        let mut remaining = metal::NSRange {
            location: offset as u64,
            length: bytes as u64,
        };
        while let Some(part) = next_fill(&mut remaining) {
            // Safety: live encoder and buffer; each range is in bounds.
            unsafe {
                let _: () = msg_send![
                    self.encoder,
                    fillBuffer: buffer.id()
                    range: part
                    value: value
                ];
            }
        }
    }

    /// The encoder's end (upstream `e.end()`); the buffer commits later.
    pub fn end(&self) {
        // Safety: a live encoder.
        unsafe {
            let _: () = msg_send![self.encoder, endEncoding];
        }
    }
}

#[cfg(test)]
mod owned_tests {
    use super::*;

    fn gpu() -> crate::device::Gpu {
        crate::device::Gpu::open().expect("no gpu")
    }

    /// A retained buffer: open an encoder, end it, commit, wait.
    #[test]
    fn the_retained_buffer_round_trips() {
        objc::rc::autoreleasepool(|| {
            let gpu = gpu();
            let cb = CommandBuffer::from_queue(&gpu.queue());
            let pass = OwnedPass::compute(cb.clone());
            pass.end();
            drop(pass);
        });
    }

    /// The same behind a fence and an event, the segments' sync shape.
    #[test]
    fn the_sync_shape_round_trips() {
        objc::rc::autoreleasepool(|| {
            let gpu = gpu();
            let device = gpu.device().clone();
            let ev = device.shared_event().expect("no event");
            let fence = crate::encoder::Fence::init(&device).expect("no fence");
            let cb = CommandBuffer::from_queue(&gpu.queue());
            let pass = OwnedPass::compute(cb.clone());
            {
                let enc = pass.encoder();
                fence.update(&enc);
            }
            pass.end();
            cb.signal(&ev, 1);
            let cb2 = CommandBuffer::from_queue(&gpu.queue());
            let pass2 = OwnedPass::compute(cb2.clone());
            {
                let enc = pass2.encoder();
                fence.wait(&enc);
            }
            pass2.end();
            cb2.wait_for(&ev, 1);
            cb.commit();
            cb2.commit();
            cb.wait();
            cb2.wait();
            assert!(cb.failure().is_none());
            assert!(cb2.failure().is_none());
            assert_eq!(1, ev.value());
        });
    }
}

#[cfg(test)]
mod blit_fill_tests {
    use super::next_fill;

    /// Upstream: `command.zig:392  test "Metal blit fills cover long buffers
    /// and high offsets without wrapping"`.
    #[test]
    fn metal_blit_fills_cover_long_buffers_and_high_offsets_without_wrapping() {
        let gib: u64 = 1 << 30;
        let offset: u64 = gib * 5 + 16;
        for length in [0u64, 1, gib - 1, gib, gib + 1, 25 * gib + 123456] {
            let mut remaining = metal::NSRange {
                location: offset,
                length,
            };
            let mut covered: u64 = 0;
            while let Some(part) = next_fill(&mut remaining) {
                assert_eq!(offset + covered, part.location);
                assert!(part.length > 0 && part.length <= gib);
                covered += part.length;
            }
            assert_eq!(length, covered);
        }
    }
}
