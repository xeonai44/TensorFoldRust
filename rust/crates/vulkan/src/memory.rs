//! Owned Vulkan buffers and the checked geometry of their ranges and
//! bindings.
//!
//! Port of `zig/src/vulkan/memory.zig` (188 lines). Buffer creation and
//! teardown are hardware-only walks and are left to the GPU host; the range,
//! binding, size and memory-type rules are ported with their upstream tests.

use crate::device::Device;
use crate::runtime::{self, Error};
use crate::vk::{self, DescriptorBufferInfo, Handle};

/// `device`: DEVICE_LOCAL, for kernels; `staging`: HOST_VISIBLE and mapped
/// for its life, for uploads and readbacks.
///
/// Upstream: `memory.zig:9  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Device,
    Staging,
}

/// A Vulkan buffer and its host-visible metadata.
///
/// Upstream: `memory.zig:19  pub const Buffer`.
#[derive(Clone, Copy)]
pub struct Buffer {
    pub dev: *const Device,
    pub handle: Handle,
    pub memory: Handle,
    /// The VkBuffer's size in bytes.
    pub len: u64,
    pub kind: Kind,
    /// The whole allocation's host view, for staging buffers only.
    pub mapped: Option<*mut u8>,
    pub coherent: bool,
}

impl Buffer {
    /// Frees the buffer; call only when no submission using it can still be
    /// pending.
    ///
    /// Upstream: `memory.zig:60  pub fn deinit`.
    pub fn deinit(&mut self) {
        // SAFETY: the device pointer is live while the buffer is.
        let dev = unsafe { &*self.dev };
        if let Some(f) = dev.api.vk_destroy_buffer {
            // SAFETY: the buffer was created on this device and is destroyed once.
            unsafe { f(dev.handle, self.handle, std::ptr::null()) };
        }
        if let Some(f) = dev.api.vk_free_memory {
            // SAFETY: the allocation belongs to this device and is freed once.
            unsafe { f(dev.handle, self.memory, std::ptr::null()) };
        }
    }

    /// Staging bytes only; refuses device-local buffers and lengths beyond
    /// the host's address space.
    ///
    /// Upstream: `memory.zig:69  pub fn bytes`.
    ///
    pub fn bytes(&mut self) -> Result<&mut [u8], Error> {
        let m = self.mapped.ok_or(Error::NotMapped)?;
        let len = usize::try_from(self.len).map_err(|_| Error::TooLarge)?;
        // SAFETY: `m` is the whole allocation's host mapping for a staging
        // buffer and `len` is its VkBuffer length, checked against usize.
        Ok(unsafe { std::slice::from_raw_parts_mut(m, len) })
    }

    /// Makes host writes visible to the device; a coherent staging buffer
    /// needs nothing.
    ///
    /// Upstream: `memory.zig:76  pub fn flush`.
    pub fn flush(&self) -> Result<(), Error> {
        if self.mapped.is_none() {
            return Err(Error::NotMapped);
        }
        if self.coherent {
            return Ok(());
        }
        let range = self.whole_range();
        // SAFETY: the device pointer is live while the buffer is.
        let dev = unsafe { &*self.dev };
        let api = dev.api;
        let f = api
            .vk_flush_mapped_memory_ranges
            .ok_or(Error::MissingSymbol)?;
        // SAFETY: the range describes this buffer's own allocation; the
        // entry point belongs to the device that created it.
        let r = unsafe { f(dev.handle, 1, &range) };
        runtime::check(r)
    }

    /// Makes device writes visible to the host after their fence; a coherent
    /// staging buffer needs nothing.
    ///
    /// Upstream: `memory.zig:86  pub fn invalidate`.
    pub fn invalidate(&self) -> Result<(), Error> {
        if self.mapped.is_none() {
            return Err(Error::NotMapped);
        }
        if self.coherent {
            return Ok(());
        }
        let range = self.whole_range();
        // SAFETY: the device pointer is live while the buffer is.
        let dev = unsafe { &*self.dev };
        let api = dev.api;
        let f = api
            .vk_invalidate_mapped_memory_ranges
            .ok_or(Error::MissingSymbol)?;
        // SAFETY: the range describes this buffer's own allocation; the
        // entry point belongs to the device that created it.
        let r = unsafe { f(dev.handle, 1, &range) };
        runtime::check(r)
    }

    /// The whole mapping, whose end is the allocation's end, so it meets
    /// nonCoherentAtomSize as the spec requires.
    fn whole_range(&self) -> vk::VkMappedMemoryRange {
        vk::VkMappedMemoryRange {
            s_type: vk::VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            p_next: std::ptr::null(),
            memory: self.memory,
            offset: 0,
            size: u64::MAX,
        }
    }

    /// A storage-buffer descriptor for `len` bytes at `offset`, checked
    /// against the buffer and the device's limits.
    ///
    /// Upstream: `memory.zig:104  pub fn descriptor`.
    pub fn descriptor(&self, offset: u64, len: u64) -> Result<DescriptorBufferInfo, Error> {
        // SAFETY: the device pointer is live while the buffer is.
        let dev = unsafe { &*self.dev };
        let limits = &dev.properties.limits;
        binding(
            self.len,
            offset,
            len,
            limits.min_storage_buffer_offset_alignment,
            limits.max_storage_buffer_range,
        )?;
        Ok(DescriptorBufferInfo {
            buffer: self.handle,
            offset,
            range: len,
        })
    }
}

/// `n` bytes at `offset` lie inside `total`, without overflow.
///
/// Upstream: `memory.zig:123  pub fn span`.
pub fn span(total: u64, offset: u64, n: u64) -> Result<(), Error> {
    if offset > total || n > total - offset {
        return Err(Error::OutOfRange);
    }
    Ok(())
}

/// A storage binding: nonempty, inside the buffer, its offset aligned and its
/// range within the device's maximum.
///
/// Upstream: `memory.zig:128  pub fn binding`.
pub fn binding(
    total: u64,
    offset: u64,
    n: u64,
    alignment: u64,
    max_range: u32,
) -> Result<(), Error> {
    if n == 0 {
        return Err(Error::OutOfRange);
    }
    span(total, offset, n)?;
    if alignment == 0 || offset % alignment != 0 {
        return Err(Error::Misaligned);
    }
    if n > u64::from(max_range) {
        return Err(Error::TooLarge);
    }
    Ok(())
}

/// A buffer size the device admits: nonzero, within maxBufferSize and
/// maxMemoryAllocationSize.
///
/// Upstream: `memory.zig:137  pub fn fits`.
pub fn fits(len: u64, max_buffer: u64, max_allocation: u64) -> Result<(), Error> {
    if len == 0 {
        return Err(Error::OutOfRange);
    }
    if len > max_buffer || len > max_allocation {
        return Err(Error::TooLarge);
    }
    Ok(())
}

/// One physical-device memory type.
///
/// Upstream: `memory.zig:151  c.VkMemoryType`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryType {
    pub property_flags: u32,
}

/// The physical device's memory types.
///
/// Upstream: `memory.zig:151  c.VkPhysicalDeviceMemoryProperties`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [MemoryType; 32],
}

/// The first type in `bits` with every `required` flag, preferring one that
/// also has every `preferred` flag.
///
/// Upstream: `memory.zig:151  pub fn memoryType`.
pub fn memory_type(
    props: &PhysicalDeviceMemoryProperties,
    bits: u32,
    required: u32,
    preferred: u32,
) -> Option<u32> {
    let mut fallback: Option<u32> = None;
    let count = props.memory_type_count.min(props.memory_types.len() as u32);
    for (i, t) in props.memory_types[..count as usize].iter().enumerate() {
        if bits >> i & 1 == 0 || t.property_flags & required != required {
            continue;
        }
        if t.property_flags & preferred == preferred {
            return Some(i as u32);
        }
        if fallback.is_none() {
            fallback = Some(i as u32);
        }
    }
    fallback
}

// The host-side use flags the upstream module names.
pub const HOST_VISIBLE: u32 = vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
pub const HOST_COHERENT: u32 = vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
pub const HOST_CACHED: u32 = vk::VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
pub const DEVICE_LOCAL: u32 = vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

#[cfg(test)]
mod tests {
    #![allow(clippy::field_reassign_with_default)]
    use super::*;

    /// Mirrors memory.zig:170: ranges stay inside their buffer without
    /// overflow.
    #[test]
    fn ranges_stay_inside_their_buffer_without_overflow() {
        assert_eq!(span(64, 0, 64), Ok(()));
        assert_eq!(span(64, 64, 0), Ok(()));
        assert_eq!(span(64, 16, 48), Ok(()));
        assert_eq!(span(64, 16, 49), Err(Error::OutOfRange));
        assert_eq!(span(64, 65, 0), Err(Error::OutOfRange));
        assert_eq!(span(64, 8, u64::MAX), Err(Error::OutOfRange));
        assert_eq!(span(u64::MAX, u64::MAX, 1), Err(Error::OutOfRange));
    }

    /// Mirrors memory.zig:178: storage bindings are nonempty, aligned and
    /// within the range limit.
    #[test]
    fn storage_bindings_are_nonempty_aligned_and_within_the_range_limit() {
        assert_eq!(binding(4096, 256, 1024, 256, 1 << 27), Ok(()));
        assert_eq!(binding(4096, 0, 4096, 16, 4096), Ok(()));
        assert_eq!(binding(4096, 0, 0, 16, 4096), Err(Error::OutOfRange));
        assert_eq!(
            binding(4096, 256, 3841, 256, 1 << 27),
            Err(Error::OutOfRange)
        );
        assert_eq!(
            binding(4096, 64, 64, 256, 1 << 27),
            Err(Error::Misaligned)
        );
        assert_eq!(
            binding(4096, 0, 64, 0, 1 << 27),
            Err(Error::Misaligned)
        );
        assert_eq!(
            binding(1 << 30, 0, (1 << 27) + 4, 16, 1 << 27),
            Err(Error::TooLarge)
        );
    }

    /// Mirrors memory.zig:184: buffer sizes are nonzero and within both device
    /// maxima.
    #[test]
    fn buffer_sizes_are_nonzero_and_within_both_device_maxima() {
        assert_eq!(fits(1, 1 << 30, 1 << 31), Ok(()));
        assert_eq!(fits(1 << 30, 1 << 30, 1 << 31), Ok(()));
        assert_eq!(fits(0, 1 << 30, 1 << 31), Err(Error::OutOfRange));
        assert_eq!(
            fits((1 << 30) + 1, 1 << 30, 1 << 31),
            Err(Error::TooLarge)
        );
        assert_eq!(
            fits((1 << 31) + 1, 1 << 32, 1 << 31),
            Err(Error::TooLarge)
        );
    }

    /// Mirrors memory.zig:192: memory types honor the buffer's bits, required
    /// flags and preferred flags.
    #[test]
    fn memory_types_honor_the_buffers_bits_required_flags_and_preferred_flags() {
        let mut props = PhysicalDeviceMemoryProperties::default();
        props.memory_type_count = 3;
        props.memory_types[0].property_flags = HOST_VISIBLE | HOST_COHERENT;
        props.memory_types[1].property_flags = DEVICE_LOCAL;
        props.memory_types[2].property_flags = HOST_VISIBLE | HOST_COHERENT | HOST_CACHED;
        assert_eq!(memory_type(&props, 0b111, DEVICE_LOCAL, 0), Some(1));
        assert_eq!(
            memory_type(&props, 0b111, HOST_VISIBLE, HOST_COHERENT | HOST_CACHED),
            Some(2)
        );
        assert_eq!(
            memory_type(&props, 0b011, HOST_VISIBLE, HOST_COHERENT | HOST_CACHED),
            Some(0)
        );
        assert_eq!(memory_type(&props, 0b010, HOST_VISIBLE, 0), None);
        assert_eq!(memory_type(&props, 0b101, DEVICE_LOCAL, 0), None);
        props.memory_type_count = 2;
        assert_eq!(
            memory_type(&props, 0b111, HOST_VISIBLE, HOST_COHERENT | HOST_CACHED),
            Some(0)
        );
        props.memory_type_count = 99;
        assert_eq!(
            memory_type(&props, 0b111, HOST_VISIBLE, HOST_COHERENT | HOST_CACHED),
            Some(2)
        );
    }
}
