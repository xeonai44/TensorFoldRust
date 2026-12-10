//! The command session's Metal surface: the owning pass over the real queue.
//!
//! Instantiates [`crate::command_session::Metal`] with the ported Metal host
//! types (ADR-034/035): the retained command buffer, the owning compute pass,
//! the blit encoder, the engine queue and the backend's buffers.

use crate::command_session::{Metal, SessionError, Status};
use crate::owned_pass::Pass;
use crate::sync::{CommandBuffer, OwnedBlit};
use crate::{Buffer, Queue};
use ::metal::MTLCommandBufferStatus;

/// The real Metal surface for [`crate::command_session::Session`].
pub struct MetalSurface;

impl Metal for MetalSurface {
    type Buffer = Buffer;
    type Queue = Queue;
    type CommandBuffer = CommandBuffer;
    type ComputeEncoder = Pass;
    type Blit = OwnedBlit;
    /// The encode scope keeps its own autorelease pool (the port's `pool`
    /// helper), so the session has none to push.
    type Pool = ();

    fn command_buffer(queue: &Queue) -> CommandBuffer {
        CommandBuffer::from_queue(queue)
    }
    fn retain(buffer: &CommandBuffer) -> CommandBuffer {
        buffer.clone()
    }
    fn compute(buffer: &CommandBuffer) -> Pass {
        Pass::open(buffer.clone())
    }
    fn blit(buffer: &CommandBuffer) -> OwnedBlit {
        OwnedBlit::blit(buffer.clone())
    }
    fn end_compute(encoder: &mut Pass) {
        encoder.end();
    }
    fn commit(buffer: &CommandBuffer) {
        buffer.commit();
    }
    fn wait_within(buffer: &CommandBuffer, ms: u64) -> Result<(), SessionError> {
        buffer
            .wait_within(ms)
            .map_err(|_| SessionError::MetalCommandTimeout)
    }
    fn status(buffer: &CommandBuffer) -> Status {
        match buffer.status() {
            MTLCommandBufferStatus::NotEnqueued => Status::NotEnqueued,
            MTLCommandBufferStatus::Enqueued => Status::Enqueued,
            MTLCommandBufferStatus::Committed => Status::Committed,
            MTLCommandBufferStatus::Scheduled => Status::Scheduled,
            MTLCommandBufferStatus::Completed => Status::Completed,
            MTLCommandBufferStatus::Error => Status::Error,
        }
    }
    fn failure(buffer: &CommandBuffer) -> Option<String> {
        buffer.failure()
    }
    fn gpu_seconds(buffer: &CommandBuffer) -> f64 {
        buffer.gpu_seconds()
    }
    fn pool_push() {}
    fn pool_pop(_: ()) {}
    fn blit_copy(
        blit: &OwnedBlit,
        to: &Buffer,
        to_offset: usize,
        from: &Buffer,
        from_offset: usize,
        n: usize,
    ) {
        blit.copy(from, from_offset, to, to_offset, n);
    }
    fn blit_fill(blit: &OwnedBlit, buffer: &Buffer, offset: usize, n: usize, value: u8) {
        blit.fill(buffer, offset, n, value);
    }
    fn blit_end(blit: OwnedBlit) {
        blit.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command_session::Session;

    /// The live gate: a real queue copies and fills buffers through the
    /// session, drains them, and cuts a span without faults.
    #[test]
    fn a_real_queue_runs_the_session() {
        let Some(gpu) = crate::Gpu::open() else {
            return;
        };
        let mut s = Session::<MetalSurface>::init(gpu.queue());
        let from = gpu.device().buffer_with_data(&[1u8, 2, 3, 4, 5, 6, 7, 8]);
        let to = gpu.device().buffer_with_len(8);
        // a zero-length copy opens nothing
        s.copy(&to, 0, &from, 0, 0).unwrap();
        s.copy(&to, 0, &from, 0, 8).unwrap();
        s.drain().unwrap();
        assert_eq!(to.bytes(), &[1, 2, 3, 4, 5, 6, 7, 8]);

        // fill through the session's blit path
        s.zero(&to, 0, 8).unwrap();
        s.drain().unwrap();
        assert_eq!(to.bytes(), &[0; 8]);

        // the encoder path and a cut that reopens
        s.begin().unwrap();
        let _ = s.encoder().unwrap();
        let seconds = s.cut().unwrap();
        assert!(seconds >= 0.0);
        s.discard();
        s.deinit().unwrap();
    }
}
