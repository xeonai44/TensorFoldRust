//! Honest device tensor views: a byte range of one buffer with a fixed
//! element kind, checked before any shader sees it.
//!
//! Port of `zig/src/vulkan/tensor.zig` (134 lines).

use crate::dispatch;
use crate::memory;
use crate::memory::Buffer;
use crate::runtime::Error;

/// The element kinds stage 1 moves and computes; bf16 rides storage as raw
/// uint16 bits.
///
/// Upstream: `tensor.zig:9  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    Bf16,
    U32,
    U16,
}

impl Kind {
    /// Bytes per element; every kind is 2 or 4, so 4-aligned byte offsets are
    /// element-aligned.
    ///
    /// Upstream: `tensor.zig:16  pub fn size`.
    pub const fn size(self) -> u64 {
        match self {
            Kind::F32 | Kind::U32 => 4,
            Kind::Bf16 | Kind::U16 => 2,
        }
    }
}

/// `elements` of `kind` in bytes, refusing overflow.
///
/// Upstream: `tensor.zig:25  pub fn extent`.
pub fn extent(kind: Kind, elements: u64) -> Result<u64, Error> {
    elements
        .checked_mul(kind.size())
        .ok_or(Error::TooLarge)
}

/// A checked `{ byte_offset, elements, kind }` window over one buffer; never
/// a raw device address.
///
/// Upstream: `tensor.zig:33  pub const View`.
#[derive(Clone, Copy)]
pub struct View {
    pub buffer: *const Buffer,
    pub byte_offset: u64,
    pub elements: u64,
    pub kind: Kind,
}

impl View {
    /// A nonempty, 4-byte-aligned, word-padded window inside `buffer`; bf16/u16
    /// windows hold whole words.
    ///
    /// Upstream: `tensor.zig:40  pub fn init`.
    pub fn init(
        buffer: *const Buffer,
        kind: Kind,
        byte_offset: u64,
        elements: u64,
    ) -> Result<View, Error> {
        if elements == 0 {
            return Err(Error::OutOfRange);
        }
        if byte_offset % 4 != 0 {
            return Err(Error::Misaligned);
        }
        let bytes = extent(kind, elements)?;
        // SAFETY: the caller passes a live buffer for the duration of the view.
        let buf = unsafe { &*buffer };
        memory::span(buf.len, byte_offset, bytes)?;
        if bytes % 4 != 0 {
            return Err(Error::Misaligned); // std430 word transport: a ragged tail drops its last element
        }
        Ok(View {
            buffer,
            byte_offset,
            elements,
            kind,
        })
    }

    /// Upstream: `tensor.zig:53  pub fn byteLen`.
    pub fn byte_len(&self) -> u64 {
        self.elements * self.kind.size() // init proved this fits and is word-padded
    }

    /// A subwindow starting `first` elements in; it cannot escape the window
    /// it slices, only the buffer.
    ///
    /// Upstream: `tensor.zig:58  pub fn slice`.
    pub fn slice(&self, first: u64, elements: u64) -> Result<View, Error> {
        if first > self.elements || elements > self.elements - first {
            return Err(Error::OutOfRange);
        }
        View::init(
            self.buffer,
            self.kind,
            self.byte_offset + first * self.kind.size(),
            elements,
        )
    }

    /// The window's byte offset as an element index, as the shaders' push
    /// constants carry offsets.
    ///
    /// Upstream: `tensor.zig:64  pub fn elemOffset32`.
    pub fn elem_offset32(&self) -> Result<u32, Error> {
        u32::try_from(self.byte_offset / self.kind.size()).map_err(|_| Error::TooLarge)
    }

    /// Upstream: `tensor.zig:68  pub fn elemCount32`.
    pub fn elem_count32(&self) -> Result<u32, Error> {
        u32::try_from(self.elements).map_err(|_| Error::TooLarge)
    }

    /// The descriptor range this window binds: its own base, so shader element
    /// offsets start at zero.
    ///
    /// Upstream: `tensor.zig:72  pub fn bind`.
    pub fn bind(&self) -> dispatch::Binding {
        dispatch::Binding {
            buffer: self.buffer,
            offset: self.byte_offset,
            len: self.byte_len(),
        }
    }

    /// Whether two windows overlap (same buffer only); used to refuse aliasing
    /// before Pipeline.bind does.
    ///
    /// Upstream: `tensor.zig:77  pub fn overlaps`.
    pub fn overlaps(&self, other: &View) -> bool {
        std::ptr::eq(self.buffer, other.buffer)
            && self.byte_offset < other.byte_offset + other.byte_len()
            && other.byte_offset < self.byte_offset + self.byte_len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::memory::{Buffer, Kind as BufferKind};

    fn fake_buffer(dev: &Device, len: u64) -> Buffer {
        Buffer {
            dev: dev as *const Device,
            handle: std::ptr::null_mut(),
            memory: std::ptr::null_mut(),
            len,
            kind: BufferKind::Device,
            mapped: None,
            coherent: false,
        }
    }

    /// Mirrors tensor.zig:84: views hold their geometry and refuse empty,
    /// misaligned and out-of-range windows.
    #[test]
    fn views_hold_their_geometry_and_refuse_empty_misaligned_and_out_of_range_windows() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 1024);
        let v = View::init(&buf, Kind::F32, 16, 128).expect("view");
        assert_eq!(v.byte_offset, 16);
        assert_eq!(v.byte_len(), 512);
        assert_eq!(v.elem_offset32(), Ok(4));
        assert_eq!(v.elem_count32(), Ok(128));
        assert_eq!(View::init(&buf, Kind::F32, 0, 0).err(), Some(Error::OutOfRange));
        assert_eq!(View::init(&buf, Kind::F32, 2, 8).err(), Some(Error::Misaligned));
        assert_eq!(View::init(&buf, Kind::F32, 512, 129).err(), Some(Error::OutOfRange));
        assert_eq!(View::init(&buf, Kind::F32, 1024, 1).err(), Some(Error::OutOfRange));
        assert_eq!(extent(Kind::Bf16, u64::MAX / 2 + 1), Err(Error::TooLarge));
    }

    /// Mirrors tensor.zig:98: bf16 and u16 windows must end on a word
    /// boundary.
    #[test]
    fn bf16_and_u16_windows_must_end_on_a_word_boundary() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 64);
        assert_eq!(View::init(&buf, Kind::Bf16, 0, 3).err(), Some(Error::Misaligned));
        assert!(View::init(&buf, Kind::Bf16, 8, 4).is_ok());
        assert_eq!(View::init(&buf, Kind::U16, 0, 1).err(), Some(Error::Misaligned));
    }

    /// Mirrors tensor.zig:105: slices stay inside their window and keep the
    /// base offset.
    #[test]
    fn slices_stay_inside_their_window_and_keep_the_base_offset() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 256);
        let v = View::init(&buf, Kind::U32, 32, 32).expect("view");
        let s = v.slice(4, 8).expect("slice");
        assert_eq!(s.byte_offset, 48);
        assert_eq!(s.elements, 8);
        assert_eq!(v.slice(33, 1).err(), Some(Error::OutOfRange));
        assert_eq!(v.slice(0, 33).err(), Some(Error::OutOfRange));
        assert_eq!(v.slice(31, 2).err(), Some(Error::OutOfRange)); // may not escape past the window's end
        assert_eq!(v.slice(5, u64::MAX).err(), Some(Error::OutOfRange));
    }

    /// Mirrors tensor.zig:117: element offsets past 32 bits refuse instead of
    /// wrapping.
    #[test]
    fn element_offsets_past_32_bits_refuse_instead_of_wrapping() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, (1 << 34) + 64);
        let v = View::init(&buf, Kind::U32, 4, (1 << 32) + 1).expect("view");
        assert_eq!(v.elem_count32(), Err(Error::TooLarge));
        assert_eq!(v.elem_offset32(), Ok(1));
    }

    /// Mirrors tensor.zig:124: overlap is same-buffer range intersection.
    #[test]
    fn overlap_is_same_buffer_range_intersection() {
        let dev = Device::default();
        let buf = fake_buffer(&dev, 256);
        let other = fake_buffer(&dev, 256);
        let a = View::init(&buf, Kind::U32, 0, 16).expect("a");
        let b = View::init(&buf, Kind::U32, 64, 16).expect("b");
        let c = View::init(&buf, Kind::U32, 60, 4).expect("c");
        let d = View::init(&other, Kind::U32, 0, 16).expect("d");
        assert!(a.overlaps(&c));
        assert!(!a.overlaps(&b));
        assert!(!a.overlaps(&d));
    }
}
