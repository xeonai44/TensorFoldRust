//! Device memory descriptors and the pinned-host shapes.
//!
//! Port of `zig/src/xpu/memory.zig` (90 lines). Allocation/fill/copy calls
//! need the XPU context/stream FFI; the bounded device-range checks are
//! ported as safe owned helpers.

use crate::context::Error;

/// A device allocation's bounded address window.
///
/// Upstream: `memory.zig:8  pub const DeviceBuffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceBuffer {
    pub ptr: Option<usize>,
    pub len: usize,
}

impl DeviceBuffer {
    /// The device address `offset` bytes in; out of range is refused.
    ///
    /// Upstream: `memory.zig:33  pub fn at`.
    pub fn at(self, offset: usize) -> Result<Option<usize>, Error> {
        if offset > self.len {
            return Err(Error::Invalid);
        }
        Ok(self.ptr.map(|p| p + offset))
    }

    /// The checked range address (`span` upstream).
    pub fn span(self, offset: usize, n: usize) -> Result<Option<usize>, Error> {
        if offset > self.len || n > self.len - offset {
            return Err(Error::Invalid);
        }
        self.at(offset)
    }
}

/// Page-locked host memory the device copies from and to without staging.
///
/// Upstream: `memory.zig:70  pub const HostBuffer`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostBuffer {
    pub bytes: Vec<u8>,
}

impl HostBuffer {
    /// Upstream: `memory.zig:83  pub fn slice` over a 4-byte element type.
    pub fn slice_u32(&self) -> Vec<u32> {
        self.bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: device buffer ranges refuse past-end offsets and preserve
    /// the offset arithmetic.
    #[test]
    fn device_buffer_ranges_refuse_past_end_offsets_and_preserve_offset_arithmetic() {
        let b = DeviceBuffer {
            ptr: Some(0x1000),
            len: 256,
        };
        assert_eq!(b.at(16), Ok(Some(0x1010)));
        assert_eq!(b.at(257), Err(Error::Invalid));
        assert_eq!(b.span(0, 256), Ok(Some(0x1000)));
        assert_eq!(b.span(1, 256), Err(Error::Invalid));
        let h = HostBuffer {
            bytes: 7u32.to_le_bytes().to_vec(),
        };
        assert_eq!(h.slice_u32(), vec![7u32]);
    }
}
