//! The audio tower's weights and schedule: the host-testable pieces.
//!
//! Port of the host surface of `zig/src/families/qwen3_asr/tower.zig` (219
//! lines). The generic `Weights::load`, `Buffers::alloc`, `front` and `encode`
//! take a device runner (`r`) and upload (`up`) seam that belong to the CUDA/XPU
//! backends; those are not ported here (their host layouts `Layer`, `Act` and
//! `Buffers` sizes are documented below for the follow-up GPU slice).

/// A GELU after a Linear, or none.
/// Upstream: `tower.zig:12  pub const Act`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    None,
    Gelu,
}

/// f32 to bf16 bits, nearest even (torch's cast of features to the model dtype).
/// Upstream: `tower.zig:101  pub fn bf16Bits`.
#[must_use]
pub fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `tower.zig:215`.
    #[test]
    fn bf16_bits_nearest_even() {
        assert_eq!(0x3f80u16, bf16_bits(1.0 + 1.0 / 256.0));
        assert_eq!(0x3f82u16, bf16_bits(1.0 + 3.0 / 256.0));
    }
}
