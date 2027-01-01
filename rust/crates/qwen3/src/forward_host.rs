//! Host-safe helpers from `zig/src/families/qwen3/forward.zig`.
//!
//! Port of `SPAN` (`:10`) and `scaleOf` (`:24`-`:26`). The batched forward
//! itself (`lastRows`, `layerInputs`, `layerRows`) rides the HIP operator
//! surface and stays a device gap.

/// Rows of one block of row-wise work, and of one attention query block.
/// Upstream: `forward.zig:10  pub const SPAN`.
pub const SPAN: usize = 2048;

/// `head_dim ** -0.5` in double, as Python has it, passed as fp32.
///
/// Upstream: `forward.zig:23  pub fn scaleOf`.
#[must_use]
pub fn scale_of(head_dim: usize) -> f32 {
    (head_dim as f64).powf(-0.5) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: `forward.zig` has no inline walk for `scaleOf`; the exact
    /// fp32 values of the served head widths and the zero-width edge are pinned.
    #[test]
    fn port_added_scale_of_pins_served_head_widths() {
        assert_eq!(SPAN, 2048);
        assert_eq!(0.125f32, scale_of(64));
        assert_eq!(f32::INFINITY, scale_of(0));
        // 128 ** -0.5 = 0.08838834764831845, rounded to nearest f32.
        assert_eq!(1_035_273_459, scale_of(128).to_bits());
        assert_eq!(0.25f32, scale_of(16));
        // Python's double square root for 256.
        assert_eq!(0.0625f32, scale_of(256));
    }
}
