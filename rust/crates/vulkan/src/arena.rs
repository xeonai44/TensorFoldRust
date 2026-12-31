//! Arena suballocation of aligned device-local views.
//!
//! Port of the pure-host cursor subset of `zig/src/vulkan/arena.zig`
//! (109 lines, 4 walks): aligned `alloc`, `mark`, `reset`, `used` and
//! `capacity` over a buffer's metadata. The device `init` that allocates the
//! backing `VkBuffer` (and `Buffer::init`, absent from the Rust port) stays a
//! hardware gap; `deinit` delegates to the buffer's own teardown.

use crate::memory::Buffer;
use crate::runtime::Error;
use crate::tensor::{Kind, View};

/// A suballocating arena over one buffer's byte range.
///
/// Upstream: `arena.zig:9  pub const Arena`.
pub struct Arena {
    pub buffer: Buffer,
    /// Next free byte; only grows through `alloc` and shrinks through `reset`.
    pub next: u64,
    /// Every allocation's alignment: the device's storage offset alignment, at
    /// least a word.
    pub alignment: u64,
}

impl Arena {
    /// Host-side constructor for an already-created buffer, applying
    /// upstream's `init` alignment rule
    /// (`max(minStorageBufferOffsetAlignment, 4)`).
    ///
    /// Labelled adaptation: upstream `arena.zig:17  init` also calls
    /// `memory.fits` and `Buffer.init(dev, .device, bytes)`; the Rust port has
    /// no `Buffer::init` yet, so the device allocation stays a hardware gap.
    pub fn with_buffer(buffer: Buffer, min_storage_buffer_offset_alignment: u64) -> Arena {
        Arena {
            buffer,
            next: 0,
            alignment: min_storage_buffer_offset_alignment.max(4),
        }
    }

    /// Frees the arena's buffer; call only after the last submission using any
    /// of its views returned success.
    ///
    /// Upstream: `arena.zig:27  pub fn deinit`.
    pub fn deinit(&mut self) {
        self.buffer.deinit();
    }

    fn align_up(value: u64, alignment: u64) -> Result<u64, Error> {
        if alignment == 0 {
            return Ok(value);
        }
        let raw = value.checked_add(alignment - 1).ok_or(Error::OutOfMemory)?;
        Ok(raw / alignment * alignment)
    }

    /// Returns an aligned view or named error; the cursor advances only after
    /// a full fit, so failure wastes nothing.
    ///
    /// Upstream: `arena.zig:32  pub fn alloc`.
    pub fn alloc(&mut self, kind: Kind, elements: u64) -> Result<View, Error> {
        if elements == 0 {
            return Err(Error::Invalid);
        }
        let start = Self::align_up(self.next, self.alignment)?;
        let v = match View::init(&self.buffer, kind, start, elements) {
            Ok(v) => v,
            Err(Error::OutOfRange) => return Err(Error::OutOfMemory),
            Err(e) => return Err(e),
        };
        let end = v
            .byte_offset
            .checked_add(v.byte_len())
            .ok_or(Error::OutOfMemory)?;
        // Round the committed cursor up so every mark/reset boundary is an allocation boundary.
        self.next = Self::align_up(end, self.alignment)?;
        Ok(v)
    }

    /// The cursor to reset to; taken before the allocations it unwinds.
    ///
    /// Upstream: `arena.zig:43  pub fn mark`.
    pub fn mark(&self) -> u64 {
        self.next
    }

    /// Winds the cursor back to an earlier mark; call only after the serial
    /// commands using those views completed.
    ///
    /// Upstream: `arena.zig:48  pub fn reset`.
    pub fn reset(&mut self, to: u64) -> Result<(), Error> {
        if to > self.next {
            return Err(Error::OutOfRange);
        }
        if self.alignment != 0 && to % self.alignment != 0 {
            return Err(Error::Misaligned);
        }
        self.next = to;
        Ok(())
    }

    /// Upstream: `arena.zig:54  pub fn used`.
    pub fn used(&self) -> u64 {
        self.next
    }

    /// Upstream: `arena.zig:58  pub fn capacity`.
    pub fn capacity(&self) -> u64 {
        self.buffer.len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::memory::{self, Kind as BufferKind};

    fn arena(len: u64, alignment: u64) -> Arena {
        let dev: &'static Device = Box::leak(Box::new(Device::default()));
        let buffer = Buffer {
            dev: dev as *const Device,
            handle: std::ptr::null_mut(),
            memory: std::ptr::null_mut(),
            len,
            kind: BufferKind::Device,
            mapped: None,
            coherent: false,
        };
        Arena {
            buffer,
            next: 0,
            alignment,
        }
    }

    /// Mirrors `arena.zig:70`: allocations are aligned, bounded and hold their
    /// geometry.
    #[test]
    fn allocations_are_aligned_bounded_and_hold_their_geometry() {
        let mut a = arena(1024, 256);
        let f = a.alloc(Kind::F32, 4).expect("f32"); // 16 bytes, cursor committed at the next 256 boundary
        assert_eq!(0, f.byte_offset);
        let b = a.alloc(Kind::Bf16, 130).expect("bf16"); // 260 bytes from 256, cursor rounds to 768
        assert_eq!(256, b.byte_offset);
        assert_eq!(768, a.used());
        assert_eq!(Err(Error::OutOfMemory), a.alloc(Kind::U32, 65).map(|_| ())); // 260 bytes past 768 cannot round-trip 1024
        assert_eq!(768, a.used()); // the failed allocation left the cursor alone
        assert!(std::ptr::eq(f.buffer, &a.buffer));
    }

    /// Mirrors `arena.zig:82`: the arena never returns empty or ragged views.
    #[test]
    fn the_arena_never_returns_empty_or_ragged_views() {
        let mut a = arena(512, 64);
        assert_eq!(Err(Error::Invalid), a.alloc(Kind::U32, 0).map(|_| ()));
        assert_eq!(Err(Error::Misaligned), a.alloc(Kind::Bf16, 1).map(|_| ())); // a two-byte tail drops its element
        assert_eq!(0, a.used());
        let ok = a.alloc(Kind::Bf16, 2).expect("bf16"); // whole words only
        assert_eq!(4, ok.byte_len());
    }

    /// Mirrors `arena.zig:91`: reset returns to an earlier mark and refuses
    /// later or misaligned marks.
    #[test]
    fn reset_returns_to_an_earlier_mark_and_refuses_later_or_misaligned_marks() {
        let mut a = arena(512, 64);
        let first = a.alloc(Kind::U32, 8).expect("first"); // bytes 0..32, cursor committed at 64
        assert_eq!(0, first.byte_offset);
        let m = a.mark();
        assert_eq!(64, m);
        let _ = a.alloc(Kind::U32, 8).expect("second"); // bytes 64..96
        a.reset(m).expect("reset");
        assert_eq!(m, a.used());
        let again = a.alloc(Kind::U32, 8).expect("again"); // lands where the reset-away allocation was
        assert_eq!(64, again.byte_offset);
        assert_eq!(Err(Error::OutOfRange), a.reset(a.used() + 64));
        assert_eq!(Err(Error::Misaligned), a.reset(17));
    }

    /// Mirrors `arena.zig:106`: a zero-capacity arena allocates nothing.
    #[test]
    fn a_zero_capacity_arena_allocates_nothing() {
        let mut a = arena(0, 16);
        assert_eq!(Err(Error::OutOfMemory), a.alloc(Kind::F32, 1).map(|_| ()));
    }

    /// Port-added: the host constructor applies the `max(alignment, 4)` rule
    /// and `capacity` reads the backing buffer length.
    #[test]
    fn with_buffer_applies_the_minimum_word_alignment_and_capacity() {
        let dev: &'static Device = Box::leak(Box::new(Device::default()));
        let buffer = Buffer {
            dev: dev as *const Device,
            handle: std::ptr::null_mut(),
            memory: std::ptr::null_mut(),
            len: 4096,
            kind: BufferKind::Device,
            mapped: None,
            coherent: false,
        };
        let a = Arena::with_buffer(buffer, 1);
        assert_eq!(a.alignment, 4);
        assert_eq!(a.capacity(), 4096);
        let _ = memory::fits(4096, u64::MAX, u64::MAX);
    }
}
