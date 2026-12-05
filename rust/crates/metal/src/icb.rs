//! Indirect command buffers for compute: dispatches encoded once on the
//! host, replayed by the GPU.
//!
//! Port of `zig/src/metal/icb.zig` (71 lines) over the Metal crate's own
//! indirect surface (`IndirectCommandBufferDescriptor` and friends), the
//! same sends upstream's dynamic `objc.msg` walk makes. macOS-gated with
//! the crate's Metal walks.

use crate::device::{Buffer, Device};
use crate::Pipeline;
use metal::MTLIndirectCommandType;

/// The buffer's refusals (upstream icb.zig:11's single error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoIndirectCommandBuffer;

impl std::fmt::Display for NoIndirectCommandBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NoIndirectCommandBuffer")
    }
}

impl std::error::Error for NoIndirectCommandBuffer {}

/// The compute dispatches' replay buffer (upstream icb.zig:13
/// IndirectCommandBuffer).
pub struct IndirectCommandBuffer {
    pub(crate) inner: metal::IndirectCommandBuffer,
    count: usize,
}

impl IndirectCommandBuffer {
    /// Room for `count` compute dispatches, each binding at most
    /// `max_buffers` buffers of its own (upstream icb.zig:18 init —
    /// concurrent dispatch and dispatch-threads, no inherited pipeline
    /// or buffers, shared storage).
    pub fn init(
        device: &Device,
        count: usize,
        max_buffers: usize,
    ) -> Result<IndirectCommandBuffer, NoIndirectCommandBuffer> {
        let desc = metal::IndirectCommandBufferDescriptor::new();
        desc.set_command_types(
            MTLIndirectCommandType::ConcurrentDispatch
                | MTLIndirectCommandType::ConcurrentDispatchThreads,
        );
        desc.set_inherit_pipeline_state(false);
        desc.set_inherit_buffers(false);
        desc.set_max_kernel_buffer_bind_count(max_buffers as u64);
        // shared storage (upstream's ResourceOptions.shared)
        let inner = device.0.new_indirect_command_buffer_with_descriptor(
            &desc,
            count as u64,
            metal::MTLResourceOptions::StorageModeShared,
        );
        Ok(IndirectCommandBuffer { inner, count })
    }

    /// One dispatch's slot (upstream icb.zig:29 command).
    pub fn command(&self, index: usize) -> Command<'_> {
        assert!(index < self.count);
        Command {
            inner: self.inner.indirect_compute_command_at_index(index as u64),
        }
    }

    /// Every dispatch's arguments back to empty (upstream icb.zig:34
    /// reset).
    pub fn reset(&self) {
        self.inner.reset_with_range(metal::NSRange::new(0, self.count as u64));
    }
}

/// One dispatch in an indirect command buffer; re-encoding it changes the
/// next replay's arguments (upstream icb.zig:44 Command).
pub struct Command<'a> {
    inner: &'a metal::IndirectComputeCommandRef,
}

impl<'a> Command<'a> {
    pub fn set_pipeline(&self, pipeline: &Pipeline) {
        self.inner.set_compute_pipeline_state(&pipeline.0);
    }

    pub fn set_buffer(&self, buffer: &Buffer, offset: usize, index: usize) {
        self.inner
            .set_kernel_buffer(index as u64, Some(&buffer.inner), offset as u64);
    }

    pub fn dispatch_groups(&self, groups: (u64, u64, u64), threads: (u64, u64, u64)) {
        self.inner.concurrent_dispatch_threadgroups(
            metal::MTLSize::new(groups.0, groups.1, groups.2),
            metal::MTLSize::new(threads.0, threads.1, threads.2),
        );
    }

    pub fn dispatch(&self, grid: (u64, u64, u64), threads: (u64, u64, u64)) {
        self.inner.concurrent_dispatch_threads(
            metal::MTLSize::new(grid.0, grid.1, grid.2),
            metal::MTLSize::new(threads.0, threads.1, threads.2),
        );
    }

    /// This dispatch starts only after every earlier one in the buffer
    /// completes (upstream icb.zig:64 setBarrier).
    pub fn set_barrier(&self) {
        self.inner.set_barrier();
    }

    pub fn clear_barrier(&self) {
        self.inner.clear_barrier();
    }
}

#[cfg(test)]
mod probes {
    use super::*;

    #[test]
    fn an_indirect_command_buffer_construction_and_reset_round_trip() {
        // upstream has no icb test; the probe proves the descriptor's
        // sends and the buffer's creation and reset answer on this GPU
        let Some(gpu) = crate::Gpu::open() else {
            return;
        };
        let icb = IndirectCommandBuffer::init(gpu.device(), 4, 8).unwrap();
        let cmd = icb.command(2);
        cmd.set_barrier();
        cmd.clear_barrier();
        icb.reset();
        // the commands' arguments are the descriptor's to reset: nothing
        // to read back, the walk's proof is the walk itself
    }
}
