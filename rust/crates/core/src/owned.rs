//! Successfully acquired resources belong to a prefix immediately, before
//! any later construction can fail.
//!
//! Port of `zig/src/core/owned.zig` (49 lines) over the port's own Metal
//! handles. The port's buffers and queues are reference-counted, so
//! "releasing" an object is dropping its retained handle (upstream's
//! `objc.release(id)`); a queue drains through a committed, waited command
//! buffer.

use tensorfold_metal::sync::CommandBuffer;
use tensorfold_metal::{Buffer, Queue};

/// One kept resource.
enum Entry {
    Object(Buffer),
    Queue(Queue),
}

/// The prefix's owner: every kept resource, drained and released together
/// (upstream owned.zig:5 Owner).
#[derive(Default)]
pub struct Owner {
    entries: Vec<Entry>,
}

/// What a drain-using owner hands its command buffers to (upstream's
/// `waiter.submit`).
pub trait Waiter {
    type Error;
    fn submit(&mut self, cb: CommandBuffer) -> Result<(), Self::Error>;
}

impl Owner {
    /// Keep a buffer, handing it back for use (upstream's `keep` for an
    /// object).
    pub fn keep_object(&mut self, value: Buffer) -> Buffer {
        self.entries.push(Entry::Object(value.clone()));
        value
    }

    /// Keep a queue, handing it back for use (upstream's `keep` for a
    /// queue).
    pub fn keep_queue(&mut self, value: Queue) -> Queue {
        self.entries.push(Entry::Queue(value.clone()));
        value
    }

    /// Wait for every kept queue's committed work (upstream owned.zig:22
    /// drain).
    pub fn drain(&self) {
        for entry in &self.entries {
            if let Entry::Queue(q) = entry {
                let cb = CommandBuffer::from_queue(q);
                cb.commit();
                cb.wait();
            }
        }
    }

    /// Hand every kept queue's command buffer to the waiter (upstream
    /// owned.zig:31 drainUsing).
    pub fn drain_using<W: Waiter>(&self, waiter: &mut W) -> Result<(), W::Error> {
        for entry in &self.entries {
            if let Entry::Queue(q) = entry {
                waiter.submit(CommandBuffer::from_queue(q))?;
            }
        }
        Ok(())
    }

    /// Release every kept resource, last first (upstream owned.zig:37
    /// release; the port's handles drop their references).
    pub fn release(&mut self) {
        for entry in self.entries.drain(..).rev() {
            match entry {
                Entry::Object(object) => drop(object),
                Entry::Queue(queue) => drop(queue),
            }
        }
    }

    /// Drain, then release (upstream owned.zig:46 deinit).
    pub fn deinit(&mut self) {
        self.drain();
        self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_owner_keeps_and_hands_back_its_resources() {
        // upstream carries no test in the file; the walk pins the paths on
        // a real device (or skips)
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            return;
        };
        let mut owner = Owner::default();
        let buffer = owner.keep_object(gpu.device().buffer_with_len(64));
        let queue = owner.keep_queue(gpu.queue());
        assert_eq!(buffer.len, 64);
        let cb = CommandBuffer::from_queue(&queue);
        cb.commit();
        cb.wait();
        owner.drain();
        struct W;
        impl Waiter for W {
            type Error = std::convert::Infallible;
            fn submit(&mut self, cb: CommandBuffer) -> Result<(), Self::Error> {
                cb.commit();
                cb.wait();
                Ok(())
            }
        }
        owner.drain_using(&mut W).unwrap();
        owner.deinit();
        // the owner released; the caller's handles still refer
        assert_eq!(buffer.len, 64);
    }
}
