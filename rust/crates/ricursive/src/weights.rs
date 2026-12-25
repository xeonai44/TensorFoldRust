//! Ripple's blend scalar: torch's bf16 sigmoid of the stored lambda.
//!
//! Port of `zig/src/families/ricursive/weights.zig` host helper (`blendOf`).
//! Checkpoint loading and Metal buffers need a device and are not part of this
//! slice.

pub use crate::config::blend_of;

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `weights.zig:145  test "ricursive weights: the blend is torch's bf16 sigmoid of the stored lambda"`.
    #[test]
    fn ricursive_weights_the_blend_is_torchs_bf16_sigmoid_of_the_stored_lambda() {
        assert_eq!(blend_of(0x0000), 0.5); // lambda 0: one half
        assert_eq!(blend_of(0x3f80), 0.73046875); // lambda 1: 0.7310586 rounds to 0.73046875
        assert_eq!(blend_of(0xbf80), 0.26953125); // lambda -1: 0.2689414 rounds to 0.26953125
    }
}
