//! The `vision_config` fields the host layout and image preparation read.
//!
//! Host subset of `zig/src/families/deepseek_v41/metal/vision.zig` (`Config`
//! at `:8`). The tower, pipelines, kernels, parser/check and the remaining
//! fields stay device/loader-side and are not ported here.

/// The release's `vision_config` fields consumed by
/// [`crate::vision_prep`] and [`crate::vision_prepare`]; defaults are the
/// shipped values.
///
/// Upstream: `vision.zig:8  pub const Config` (host subset).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    /// Side of a ViT patch (`vision.zig:13  patch`).
    pub patch: u32,
    /// Aligner downsample ratio (`vision.zig:17  ratio`).
    pub ratio: u32,
    /// Token budget for one image's span (`vision.zig:18  max_tokens`).
    pub max_tokens: u32,
    /// Small images grow to at least this many pixels (`vision.zig:19  min_pixels`).
    pub min_pixels: u32,
    /// Optional width/height cap ratio (`vision.zig:20  max_wh_ratio`).
    pub max_wh_ratio: Option<u32>,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            patch: 14,
            ratio: 3,
            max_tokens: 1024,
            min_pixels: 295_936,
            max_wh_ratio: None,
        }
    }
}

impl Config {
    /// Values in a flattened patch: three channels of patch x patch.
    ///
    /// Upstream: `vision.zig:29  pub fn patchValues`.
    #[must_use]
    pub fn patch_values(&self) -> u32 {
        3 * self.patch * self.patch
    }
}
