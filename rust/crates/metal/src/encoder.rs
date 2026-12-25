//! The compute encoder: one command buffer's compute pass, the port of
//! `zig/src/metal/command.zig`'s ComputeEncoder half.
//!
//! Upstream's encoder is a raw id over `setBuffer:offset:atIndex:`,
//! `setBytes:length:atIndex:` and `dispatchThreads:threadsPerThreadgroup:`; the port
//! wraps the `metal` crate's encoder (same selectors) behind the same method shapes,
//! so `forward.zig`'s calls translate line for line.

use crate::device::Gpu;
use crate::sync::CommandBuffer;
use crate::pipeline::Pipeline;
use metal::{MTLCommandBufferStatus, MTLSize};
use ::objc::{msg_send, sel, sel_impl};

/// One GPU: a command buffer with its compute encoder, the unit a forward encodes
/// into. Borrowed from the `Gpu` it came from; `end()` closes the encoder and
/// `commit()` hands the buffer to the GPU.
pub struct ComputePass<'a> {
    command: &'a metal::CommandBufferRef,
    encoder: &'a metal::ComputeCommandEncoderRef,
}

impl Gpu {
    /// A serial compute pass (upstream `command.zig:45  compute(.serial)`).
    pub fn compute_pass(&self) -> ComputePass<'_> {
        self.command().compute()
    }

    /// A command buffer before its encoder (upstream `command.zig:19
    /// commandBuffer`): event waits encode here, then `compute` opens the
    /// encoder — the engines' exact order.
    pub fn command(&self) -> Command<'_> {
        // No autorelease pool here: the buffer stays autoreleased on the
        // encoding thread exactly like upstream's `commandBuffer()` (its
        // engines keep a pool around the whole encode; the port's encode
        // scopes run on threads without pool pops).
        let command = self.queue_ref().new_command_buffer();
        Command { gpu: self, command }
    }
}

/// A command buffer not yet encoding (its encoder opens through
/// `compute`).
pub struct Command<'a> {
    #[allow(dead_code)] // the engine's command/encoder pairing keeps the gpu for its lifetime
    gpu: &'a Gpu,
    command: &'a metal::CommandBufferRef,
}

impl<'a> Command<'a> {
    /// Upstream: `command.zig:55  waitFor` — the buffer's work waits for
    /// the shared event's value, encoded before any of it.
    pub fn wait_event(&self, event: &crate::sync::SharedEvent, value: u64) {
        // Safety: live objects; the wait encodes before the encoder opens.
        unsafe {
            let id = self.command as *const _ as *mut ::objc::runtime::Object;
            let _: () = msg_send![id, encodeWaitForEvent: event.id value: value];
        }
    }

    /// The buffer signals the shared event at its end (upstream
    /// command.zig:60  signal — the rounds' pipelines signal ahead).
    pub fn signal_event(&self, event: &crate::sync::SharedEvent, value: u64) {
        // Safety: live objects; the signal encodes with the buffer's work.
        unsafe {
            let id = self.command as *const _ as *mut ::objc::runtime::Object;
            let _: () = msg_send![id, encodeSignalEvent: event.id value: value];
        }
    }

    /// The encoder opens (upstream `command.zig:45  compute(.serial)`).
    pub fn compute(self) -> ComputePass<'a> {
        let encoder = self.command.new_compute_command_encoder();
        ComputePass { command: self.command, encoder }
    }

}

impl<'a> ComputePass<'a> {
    /// The encoder this pass exposes; its lifetime is the pass's.
    pub fn encoder(&self) -> Encoder<'a> {
        Encoder::from_ref(self.encoder)
    }

    /// End the encoder and commit without waiting: the retained command
    /// buffer comes back to wait on later (the keeps and drafts committed
    /// ahead of the next window's encoding).
    ///
    /// Upstream: slots' `launch` (command.zig:77 `commit` + `retain`).
    pub fn launch(self) -> CommandBuffer {
        self.encoder.end_encoding();
        self.command.commit();
        CommandBuffer::retain_ref(self.command)
    }

    /// End the encoder, signal the shared event, commit and wait — the
    /// engines' finish: the event orders the next buffer on this one, and
    /// the GPU span comes back with the failure.
    ///
    /// Upstream: `engine.zig:312 finishBy`'s end, signal, commit, wait.
    pub fn submit_signaled(self, event: &crate::sync::SharedEvent, value: u64) -> Result<(f64, f64), String> {
        self.encoder.end_encoding();
        // Safety: live objects; the signal encodes after the encoder's work.
        unsafe {
            let id = self.command as *const _ as *mut ::objc::runtime::Object;
            let _: () = msg_send![id, encodeSignalEvent: event.id value: value];
        }
        self.command.commit();
        self.command.wait_until_completed();
        let span = read_gpu_span(self.command);
        if self.command.status() != MTLCommandBufferStatus::Completed {
            return Err(failure_message(self.command));
        }
        Ok(span)
    }

    /// End the encoder, signal the shared event and commit without
    /// waiting: the retained buffer comes back to wait on later (a
    /// pipelined plain round).
    ///
    /// Upstream: `plain_rounds.zig:30-33` end, signal, commit.
    pub fn launch_signaled(self, event: &crate::sync::SharedEvent, value: u64) -> crate::sync::CommandBuffer {
        self.encoder.end_encoding();
        // Safety: as `submit_signaled`.
        unsafe {
            let id = self.command as *const _ as *mut ::objc::runtime::Object;
            let _: () = msg_send![id, encodeSignalEvent: event.id value: value];
        }
        self.command.commit();
        crate::sync::CommandBuffer::retain_ref(self.command)
    }

    /// End the encoder and hand the buffer to the GPU, then wait for it,
    /// returning the GPU span (upstream's `cb.gpuSeconds()` reads the
    /// same two timestamps).
    pub fn submit_spanned(self) -> Result<(f64, f64), String> {
        self.encoder.end_encoding();
        self.command.commit();
        self.command.wait_until_completed();
        let span = read_gpu_span(self.command);
        if self.command.status() != MTLCommandBufferStatus::Completed {
            return Err(failure_message(self.command));
        }
        Ok(span)
    }

    /// End the encoder and hand the buffer to the GPU, then wait for it.
    ///
    /// Upstream: `forward.zig:107-109  e.end(); cb.commit(); cb.wait()`, with the
    /// failure read after the wait.
    pub fn submit(self) -> Result<(), String> {
        self.encoder.end_encoding();
        self.command.commit();
        self.command.wait_until_completed();
        if self.command.status() != MTLCommandBufferStatus::Completed {
            return Err(failure_message(self.command));
        }
        Ok(())
    }
}

impl<'a> Encoder<'a> {
    /// The raw encoder (fence waits and updates need it).
    pub(crate) fn raw(&self) -> &metal::ComputeCommandEncoderRef {
        // Safety: `id` is either borrowed for 'a or retained by this Encoder;
        // the foreign-type reference is repr(transparent) over the ObjC id.
        unsafe { &*(self.id as *const metal::ComputeCommandEncoderRef) }
    }

    /// An encoder over a live raw reference (the segments' owned passes
    /// expose their open encoder the same way).
    pub(crate) fn from_raw(encoder: &'a metal::ComputeCommandEncoderRef) -> Encoder<'a> {
        Encoder::from_ref(encoder)
    }

    fn from_ref(encoder: &'a metal::ComputeCommandEncoderRef) -> Encoder<'a> {
        use metal::foreign_types::ForeignTypeRef;
        Encoder {
            id: encoder.as_ptr() as crate::objc::Id,
            owned: false,
            marker: std::marker::PhantomData,
        }
    }

    /// Adopt a newly created autoreleased encoder, retaining it and releasing
    /// any previously owned encoder. Upstream's stage-mode `encoder.* = ...`
    /// replaces the encoder handle the same way.
    pub(crate) fn replace(&mut self, encoder: crate::objc::Id) {
        debug_assert!(!encoder.is_null());
        // Safety: a live MTLComputeCommandEncoder; retain before adopting so it
        // survives the autorelease pool, and release our previous owned one.
        unsafe {
            let _: crate::objc::Id = msg_send![encoder, retain];
            if self.owned {
                let _: () = msg_send![self.id, release];
            }
        }
        self.id = encoder;
        self.owned = true;
    }

    /// A detached encoder handle for disabled-path walks: no ObjC object, and
    /// no method may be called on it (the disabled recorder returns before
    /// touching its encoder, like upstream's `undefined` encoder).
    #[cfg(test)]
    pub(crate) fn detached() -> Encoder<'static> {
        Encoder {
            id: std::ptr::null_mut(),
            owned: false,
            marker: std::marker::PhantomData,
        }
    }
}

impl Drop for Encoder<'_> {
    fn drop(&mut self) {
        if self.owned {
            // Safety: we retained this encoder in `replace`.
            let _: () = unsafe { msg_send![self.id, release] };
        }
    }
}

/// MTLFence: orders untracked work across encoders and command buffers of
/// one queue (each waits on the last update).
///
/// Port of `zig/src/core/fence.zig` (24 lines).
pub struct Fence {
    id: crate::objc::Id,
}

impl Fence {
    /// Upstream: `fence.zig:7  init` — `newFence`.
    pub fn init(device: &crate::Device) -> Result<Fence, &'static str> {
        // Safety: the device owns its lifetime; newFence returns a
        // retained object we release on drop.
        let id: crate::objc::Id = unsafe { objc::msg_send![device.id(), newFence] };
        if id.is_null() {
            return Err("no fence");
        }
        Ok(Fence { id })
    }

    /// The encoder's dispatches start after the work that last updated
    /// the fence.
    ///
    /// Upstream: `fence.zig:12  wait`.
    pub fn wait(&self, enc: &Encoder<'_>) {
        // Safety: both objects are live.
        let _: () = unsafe { objc::msg_send![enc.raw(), waitForFence: self.id] };
    }

    /// Later waits see this encoder's work complete.
    ///
    /// Upstream: `fence.zig:17  update`.
    pub fn update(&self, enc: &Encoder<'_>) {
        // Safety: both objects are live.
        let _: () = unsafe { objc::msg_send![enc.raw(), updateFence: self.id] };
    }

    /// The retained fence id (the counter fence's blit update names it).
    pub(crate) fn id(&self) -> crate::objc::Id {
        self.id
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        // Safety: we own one retained reference.
        let _: () = unsafe { objc::msg_send![self.id, release] };
    }
}

// Safety: one queue's fences are shared across its encode scopes; the
// object is only messaged on the thread that made it, like upstream's.
unsafe impl Send for Fence {}
unsafe impl Sync for Fence {}

/// The compute encoder: pipelines, buffers, inline values and dispatches.
///
/// Upstream: `command.zig` `ComputeEncoder` — `setPipeline`, `setBuffer`,
/// `setValue`/`setBytes`, `dispatchThreads`, `end`.
pub struct Encoder<'a> {
    id: crate::objc::Id,
    owned: bool,
    marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> Encoder<'a> {
    /// Upstream: `command.zig` `setPipeline`.
    pub fn set_pipeline(&self, pipeline: &Pipeline) {
        self.raw().set_compute_pipeline_state(&pipeline.0);
    }

    /// Upstream: `command.zig:137  setBuffer(buffer, offset, index)`.
    pub fn set_buffer(&self, buffer: &crate::device::Buffer, offset: usize, index: usize) {
        self.raw()
            .set_buffer(index as u64, Some(&buffer.inner), offset as u64);
    }

    /// Upstream `setThreadgroupMemory(length, index)` — dynamic
    /// threadgroup memory bytes for the current dispatch.
    pub fn set_threadgroup_memory(&self, length: usize, index: usize) {
        self.raw()
            .set_threadgroup_memory_length(index as u64, length as u64);
    }

    /// Upstream: `command.zig:142  setBytes(bytes, index)`.
    pub fn set_bytes(&self, index: usize, bytes: &[u8]) {
        self.raw()
            .set_bytes(index as u64, bytes.len() as u64, bytes.as_ptr() as _);
    }

    /// Upstream: `command.zig:146  setValue(value, index)` — any fixed-size value as
    /// inline bytes.
    pub fn set_value<T: Copy>(&self, value: &T, index: usize) {
        let bytes = unsafe {
            std::slice::from_raw_parts(std::ptr::from_ref(value).cast::<u8>(), std::mem::size_of::<T>())
        };
        self.set_bytes(index, bytes);
    }

    /// Upstream: `command.zig:155  dispatchGroups(groups, threads)` — whole-group
    /// dispatch: the grid counts threadgroups, not threads.
    pub fn dispatch_groups(&self, grid: (u64, u64, u64), group: (u64, u64, u64)) {
        self.raw().dispatch_thread_groups(
            MTLSize { width: grid.0, height: grid.1, depth: grid.2 },
            MTLSize { width: group.0, height: group.1, depth: group.2 },
        );
    }

    /// Upstream: `command.zig:165  dispatchThreads(grid, threads)` — whole-thread
    /// dispatch, grids need not divide into groups.
    pub fn dispatch(&self, grid: (u64, u64, u64), group: (u64, u64, u64)) {
        self.raw().dispatch_threads(
            MTLSize { width: grid.0, height: grid.1, depth: grid.2 },
            MTLSize { width: group.0, height: group.1, depth: group.2 },
        );
    }

    /// The buffers this encoder's dispatches read and write (upstream
    /// `useResource:usage:` — 1 read, 2 write, 3 read|write).
    pub fn use_resource(&self, buffer: &crate::device::Buffer, usage: usize) {
        // Safety: live objects; the usage bits are MTLResourceUsage. The
        // metal Buffer is repr(transparent) over the ObjC object pointer
        // (foreign-types), so as_ptr reads it back.
        use metal::foreign_types::ForeignType;
        unsafe {
            let _: () = msg_send![self.raw(), useResource: buffer.inner.as_ptr() as *mut ::objc::runtime::Object usage: usage];
        }
    }

    /// Replay `count` of the indirect command buffer's dispatches from
    /// `first` (upstream command.zig:179 execute — each replay's buffers
    /// bind where the icb's commands left them).
    pub fn execute(&self, icb: &crate::icb::IndirectCommandBuffer, first: usize, count: usize) {
        #[repr(C)]
        struct Range {
            location: u64,
            length: u64,
        }
        unsafe {
            let _: () = msg_send![self.raw(),
                executeCommandsInBuffer: &icb.inner
                withRange: Range { location: first as u64, length: count as u64 }
            ];
        }
    }

    /// Whether the encoder answers the indirect dispatch (upstream's
    /// kernels all set the pipeline's indirect flag; the gate's walks
    /// refuse cleanly when this is false).
    pub fn responds_to_indirect(&self) -> bool {
        // Safety: a live encoder.
        unsafe {
            let object = self.id;
            let responds: bool = msg_send![
                object,
                respondsToSelector: sel!(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:)
            ];
            responds
        }
    }

    /// An indirect dispatch: each threadgroup's COUNT read from `live` at
    /// `offset` bytes (3 u32s), the threads-per-group fixed (upstream
    /// command.zig:160  dispatchIndirect — the GPU-written threadgroup
    /// counts the head's levels ride).
    pub fn dispatch_indirect(&self, live: &crate::device::Buffer, offset: usize, threads: [usize; 3]) {
        let group = metal::MTLSize {
            width: threads[0] as u64,
            height: threads[1] as u64,
            depth: threads[2] as u64,
        };
        // Safety: a live encoder and buffer. The encoder's set_pipeline ran;
        // the buffer holds the grid's MTLDispatchThreadgroupsIndirectArguments.
        // The encoder ref is foreign-types' transparent wrapper: its inner id
        // is the objc object (the same read every other method's metal-rs
        // call makes).
        // Safety: a live encoder and buffer (the grid's count triple rides
        // the buffer; upstream command.zig:160's selector, read through the
        // foreign ref's object pointer).
        unsafe {
            let object = self.id;
            let _: () = msg_send![
                object,
                dispatchThreadgroupsWithIndirectBuffer: live.id()
                indirectBufferOffset: offset
                threadsPerThreadgroup: group
            ];
        }
    }

    /// A device-scope memory barrier between the encoder's dispatches
    /// (upstream `command.zig`'s `barrier` — memoryBarrierWithScope:device;
    /// the encoder must be non-concurrent or the call is a no-op Metal
    /// refuses with its own validation).
    pub fn barrier(&self) {
        // Safety: a live encoder; scope 1 = buffers (upstream types.zig:30).
        unsafe {
            let _: () = msg_send![self.id, memoryBarrierWithScope: 1usize];
        }
    }

    /// Upstream: `command.zig` `end`.
    pub fn end(&self) {
        self.raw().end_encoding();
    }
}

/// The command buffer's GPU execution span (valid once completed).
fn read_gpu_span(cb: &metal::CommandBufferRef) -> (f64, f64) {
    // Safety: a live, completed command buffer.
    unsafe {
        let start: f64 = msg_send![cb, GPUStartTime];
        let end: f64 = msg_send![cb, GPUEndTime];
        (start, end)
    }
}

/// The command buffer's failure, with its message.
fn failure_message(cb: &metal::CommandBufferRef) -> String {
    unsafe {
        let error: *mut ::objc::runtime::Object = msg_send![cb, error];
        if error.is_null() {
            return "command buffer failed".to_string();
        }
        let desc: *mut ::objc::runtime::Object = msg_send![error, localizedDescription];
        crate::objc::nsstring_text(desc)
    }
}
