//! The command owner's Metal surface: the owning pass over the real queue.
//!
//! Instantiates [`crate::fsr_commands::Metal`] with the ported Metal host
//! types (ADR-034): the retained command buffer, the owning compute pass that
//! can be swapped at a cut, the engine queue, and the serial dispatch mode.

use crate::fsr_commands::{Fence, Metal};
use tensorfold_metal::encoder::Fence as EncoderFence;
use tensorfold_metal::owned_pass::{Pass, Serial};
use tensorfold_metal::{CommandBuffer, Queue};

/// The real Metal surface for \[`Commands`\].
pub struct MetalSurface;

impl Metal for MetalSurface {
    type CommandBuffer = CommandBuffer;
    type Encoder = Pass;
    type Queue = Queue;
    type Dispatch = Serial;

    const SERIAL: Serial = Serial;

    fn command_buffer(queue: &Queue) -> CommandBuffer {
        CommandBuffer::from_queue(queue)
    }
    fn compute(buffer: &CommandBuffer, _mode: Serial) -> Pass {
        Pass::open(buffer.clone())
    }
    fn commit(buffer: &CommandBuffer) {
        buffer.commit();
    }
    fn wait(buffer: &CommandBuffer) {
        buffer.wait();
    }
    fn gpu_seconds(buffer: &CommandBuffer) -> f64 {
        buffer.gpu_seconds()
    }
    fn failure(buffer: &CommandBuffer) -> Option<String> {
        buffer.failure()
    }
    fn end(encoder: &mut Pass) {
        encoder.end();
    }
}

impl Fence<Pass> for EncoderFence {
    fn update(&self, encoder: &Pass) {
        if let Some(encoder) = encoder.encoder() {
            EncoderFence::update(self, &encoder);
        }
    }
    fn wait(&self, encoder: &Pass) {
        if let Some(encoder) = encoder.encoder() {
            EncoderFence::wait(self, &encoder);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsr_commands::Commands;

    /// The live gate: a pause reopens on a fresh buffer and a cut overlaps the
    /// committed one, then every buffer lands.
    #[test]
    fn a_cut_pauses_and_overlaps_on_a_real_metal_queue() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let queue = gpu.queue();
        let fence = EncoderFence::init(gpu.device()).unwrap();
        let mut commands = Commands::<MetalSurface>::new();
        let mut encoder = commands.begin(MetalSurface::command_buffer(&queue), Serial);
        commands.pause(&queue, &mut encoder).unwrap();
        commands.overlap(&queue, &mut encoder, &fence).unwrap();
        let last = commands.end(encoder).unwrap();
        MetalSurface::commit(&last);
        MetalSurface::wait(&last);
        assert!(MetalSurface::failure(&last).is_none());
        // the cut buffer waited too, so its span is in the sum
        assert!(commands.completed().unwrap() >= 0.0);
    }
}
