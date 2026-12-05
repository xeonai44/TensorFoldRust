//! The idle keepalive's Metal target: one tiny command buffer on the
//! engine's queue, touching its residency sets.
//!
//! Port of `zig/src/metal/keepalive.zig` (20 lines). macOS-gated.

#![cfg(target_os = "macos")]

use crate::residency::ResidencySet;
use crate::sync::CommandBuffer;
use crate::Queue;

/// A queue and the residency sets one commit keeps wired. The engine owns
/// both; this only reads them (upstream keepalive.zig:5  Target).
pub struct Target {
    pub queue: Queue,
    pub sets: Vec<ResidencySet>,
}

impl Target {
    /// The core ticker's tick: one command buffer that touches every set
    /// and commits (upstream keepalive.zig:11  tick).
    pub fn tick(&self) {
        crate::pool(|| {
            let cmd = CommandBuffer::from_queue(&self.queue);
            for set in &self.sets {
                cmd.use_residency_set(set);
            }
            cmd.commit();
        });
    }
}

// SAFETY: the tick's work is one command buffer on the queue — Metal
// command queues are thread-safe, and the idle ticker runs exactly this
// commit from its own thread (upstream's ticker thread holds the same
// target).
unsafe impl Send for Target {}
unsafe impl Sync for Target {}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tick's round trip over a real set (upstream keepalive.zig's
    /// shape, live): a buffer joins a set, the set rides a command buffer,
    /// and the tick commits it.
    #[test]
    fn the_tick_touches_the_set() {
        use crate::MTLResourceOptions;
        let Some(gpu) = crate::Gpu::open() else {
            eprintln!("no gpu; the keepalive test skips");
            return;
        };
        let device = gpu.device();
        // macOS 15+ only; older systems refuse the set
        let Ok(set) = device.residency_set(2) else {
            eprintln!("skipping: no residency sets on this macOS");
            return;
        };
        let buffer =
            device.buffer_with_options(4096, MTLResourceOptions::StorageModeShared);
        set.add(&buffer);
        set.commit();
        set.request_residency();
        let queue = gpu.queue();
        let target = Target {
            queue,
            sets: vec![set],
        };
        target.tick();
        queue_tick_wait(&target.queue);
        assert!(target.sets[0].count() >= 1);
        assert!(target.sets[0].allocated_size() >= 4096);
        target.sets[0].remove(&buffer);
        target.sets[0].commit();
    }

    fn queue_tick_wait(queue: &crate::Queue) {
        let cb = CommandBuffer::from_queue(queue);
        cb.commit();
        cb.wait();
    }
}
