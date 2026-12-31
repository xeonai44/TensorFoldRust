//! Device memory helpers for the Qwen3 CUDA engine: the scratch section
//! unit and its alignment.
//!
//! Port of the host part of `zig/src/families/qwen3/cuda/store.zig` (`unit`,
//! `up`; upstream `:5` and `:8`). The `DeviceBuffer`-backed `Store` needs a
//! CUDA driver and is not part of this slice.

/// Bytes between two scratch sections: every kernel's 16-byte loads and the
/// warp forms need this much.
///
/// Upstream: `cuda/store.zig:5  pub const unit`.
pub const UNIT: usize = 256;

/// `n` bytes rounded up to the sections' `unit`.
///
/// Upstream: `cuda/store.zig:8  pub fn up`.
#[must_use]
pub fn up(n: usize) -> usize {
    n.div_ceil(UNIT) * UNIT
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda/store.zig:45` — the sections sit a unit apart, so a
    /// shifted address stays 16-byte aligned.
    #[test]
    fn the_sections_sit_a_unit_apart_so_a_shifted_address_stays_16_byte_aligned() {
        assert_eq!(up(1), 256);
        assert_eq!(up(256), 256);
        assert_eq!(up(257), 512);
        assert_eq!(up(0), 0);
    }
}
