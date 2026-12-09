//! An owning compute pass: its command buffer stays alive while its encoder
//! is open, so a command owner can hold and swap it across a cut.
//!
//! The port's shape of `zig/src/metal/command.zig`'s encoder ownership: the
//! Zig engine keeps the command buffer beside a reassignable encoder; here
//! the pass owns the buffer and hands out a borrowed encoder.

use crate::encoder::Encoder;
use crate::sync::CommandBuffer;

/// The serial dispatch mode (upstream `.serial`); the port's passes are
/// serial.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Serial;

/// An owning compute pass over one command buffer.
pub struct Pass {
    command: CommandBuffer,
    encoder: *mut metal::ComputeCommandEncoderRef,
}

impl Pass {
    /// Open `command`'s compute encoder; the caller encodes through
    /// [`Pass::encoder`] and ends with [`Pass::end`].
    pub fn open(command: CommandBuffer) -> Pass {
        let encoder = command.raw().new_compute_command_encoder() as *const _ as *mut _;
        Pass { command, encoder }
    }

    /// The open encoder, or none once ended.
    pub fn encoder(&self) -> Option<Encoder<'_>> {
        if self.encoder.is_null() {
            return None;
        }
        // SAFETY: the pointer came from the command buffer this pass owns,
        // stays valid until its end_encoding, and is null afterwards.
        Some(Encoder::from_raw(unsafe { &*self.encoder }))
    }

    /// The command buffer behind the pass.
    pub fn command(&self) -> &CommandBuffer {
        &self.command
    }

    /// End the encoder; further encoding is refused.
    pub fn end(&mut self) {
        if let Some(encoder) = self.encoder() {
            encoder.end();
        }
        self.encoder = std::ptr::null_mut();
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        self.end();
    }
}
