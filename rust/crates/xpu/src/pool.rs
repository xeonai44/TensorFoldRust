//! Device allocations of one owner: every buffer made through it is freed
//! together, with a running byte total.
//!
//! Port of `zig/src/xpu/pool.zig` (74 lines). The allocator/stream walks need
//! the XPU context/stream FFI; the host chunk size and the bf16-to-f32
//! widening helper are ported.

/// Host bytes a weight passes through on its way to the device.
///
/// Upstream: `pool.zig:11  pub const chunk_bytes`.
pub const CHUNK_BYTES: usize = 64 << 20;

/// Upstream: `pool.zig:44  pub fn fromBf16AsF32`'s widening transform: a
/// small bf16 tensor widened to fp32 (exact, little-endian).
pub fn widen_bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 2;
    let mut wide = Vec::with_capacity(n);
    for i in 0..n {
        let bits = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        wide.push(f32::from_bits(u32::from(bits) << 16));
    }
    wide
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the staging chunk is 64 MiB and bf16 widening is exact.
    #[test]
    fn the_staging_chunk_is_64_mib_and_bf16_widening_is_exact() {
        assert_eq!(CHUNK_BYTES, 64 << 20);
        let bytes = [0x80u8, 0x3f, 0x80, 0xbf]; // 1.0, -1.0 in bf16
        assert_eq!(widen_bf16_to_f32(&bytes), vec![1.0f32, -1.0]);
        assert_eq!(widen_bf16_to_f32(&[0x00]), Vec::<f32>::new());
    }
}
