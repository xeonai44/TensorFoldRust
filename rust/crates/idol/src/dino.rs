//! Idol's DINOv3 ViT-H+/16 image encoder: its host modules wired together.
//!
//! Port of `zig/src/families/idol/dino.zig` (17 lines). The Metal encoder
//! (`dino_model`'s device passes, `dino_weights`'s Metal `load`,
//! `dino_kernels`) is device-only and left out of this host crate.

pub use crate::dino_config as config;
pub use crate::dino_host as host;
pub use crate::dino_model as model;
pub use crate::dino_reference as reference;
pub use crate::dino_weights as weights;

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors dino.zig:10's bare import block (`test { _ = ... }`): every host
    /// module is wired and exposes its geometry. Port-added runtime assertions
    /// stand in for the compile-time `_ =` imports.
    #[test]
    fn the_encoders_host_modules_are_wired() {
        assert_eq!(config::ROWS, 4101);
        assert_eq!(host::bits(1.0), 0x3f80);
        assert_eq!(model::scratch_bytes() % 256, 0);
        assert_eq!(weights::TOTAL_BYTES % 256, 0);
        let ruler = [1.0f32; 2 * config::WIDTH];
        assert!(reference::gate(&ruler, &ruler, &ruler).pass);
    }
}
