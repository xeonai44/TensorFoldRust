//! RADIO tower host geometry: the image-shape checks `Tower.features` performs
//! before any scratch copy, cast or GEMM.
//!
//! Port of the host validation in `zig/src/families/radio/tower.zig:99-116`
//! (`Tower.features`). The CUDA tower/projector, kernels, buffers and uploads
//! are hardware-only and stay out of this slice; this module only derives and
//! checks the patch geometry.

use crate::config::Config;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ImageShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ImageShape")
    }
}

impl std::error::Error for Error {}

/// Checked patch geometry of one image or video group entering the tower.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeaturesGeometry {
    /// `gh * gw` patch rows.
    pub n: usize,
    /// Whether the pixels are a video pair (`video_temporal == 2` and `pixels.len == n * video_width`).
    pub video: bool,
    /// Patch width in floats: video width when `video`, else image width.
    pub pw: usize,
    /// `3 * patch * patch`.
    pub image_width: usize,
    /// `video_temporal * image_width`.
    pub video_width: usize,
    /// `n * pw`, the required pixel length.
    pub values: usize,
    /// `max_patches * image_width`, the scratch room.
    pub room: usize,
}

/// `Tower.features`'s host validation, refusing huge products and torn shapes
/// before any CUDA access.
///
/// Upstream: `tower.zig:99  pub fn features` (`:100`-`:116`).
pub fn features_geometry(
    c: &Config,
    gh: usize,
    gw: usize,
    tokens: usize,
    pixels_len: usize,
) -> Result<FeaturesGeometry, Error> {
    let n = gh.checked_mul(gw).ok_or(Error::ImageShape)?;
    if n == 0
        || n > c.max_patches as usize
        || gh % 2 != 0
        || gw % 2 != 0
        || n / 4 != tokens
        || c.patch == 0
    {
        return Err(Error::ImageShape);
    }
    if c.video_temporal != 0 && c.video_temporal != 2 {
        return Err(Error::ImageShape);
    }
    let patch_sq = c.patch.checked_mul(c.patch).ok_or(Error::ImageShape)?;
    let image_width = 3usize.checked_mul(patch_sq).ok_or(Error::ImageShape)?;
    let video_width = c
        .video_temporal
        .checked_mul(image_width)
        .ok_or(Error::ImageShape)?;
    let video_values = n.checked_mul(video_width).ok_or(Error::ImageShape)?;
    let video = c.video_temporal == 2 && pixels_len == video_values;
    let pw = if video { video_width } else { image_width };
    let values = n.checked_mul(pw).ok_or(Error::ImageShape)?;
    let room = (c.max_patches as usize)
        .checked_mul(image_width)
        .ok_or(Error::ImageShape)?;
    if pixels_len != values || values > room {
        return Err(Error::ImageShape);
    }
    Ok(FeaturesGeometry {
        n,
        video,
        pw,
        image_width,
        video_width,
        values,
        room,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config {
            hidden: 1280,
            layers: 32,
            heads: 16,
            ffn: 5120,
            eps: 1e-6,
            patch: 16,
            prefix: 10,
            side: 128,
            projector_hidden: 20480,
            text_hidden: 4096,
            final_norm: false,
            mean: [0.5, 0.5, 0.5],
            std: [0.25, 0.25, 0.25],
            min_patches: 1024,
            max_patches: 13312,
            max_model_len: 16384,
            image_token: 18,
            video_temporal: 2,
            video_target_patches: 1024,
        }
    }

    /// Port-added: image vs video pixel width selection and the torn-shape refusals
    /// of `Tower.features` (`tower.zig:100-116`).
    #[test]
    fn features_geometry_selects_image_and_video_widths_and_refuses_torn_shapes() {
        let c = cfg();
        let image_width = 3 * 16 * 16;
        let g = features_geometry(&c, 4, 4, 4, 16 * image_width).unwrap();
        assert_eq!(g.n, 16);
        assert!(!g.video);
        assert_eq!(g.pw, image_width);
        assert_eq!(g.values, 16 * image_width);
        let v = features_geometry(&c, 4, 4, 4, 16 * 2 * image_width).unwrap();
        assert!(v.video);
        assert_eq!(v.pw, 2 * image_width);
        assert_eq!(v.values, 16 * 2 * image_width);
        // odd sides, token mismatch, torn/oversized pixels and an unsupported temporal count all refuse
        assert_eq!(
            features_geometry(&c, 3, 4, 3, 12 * image_width),
            Err(Error::ImageShape)
        );
        assert_eq!(
            features_geometry(&c, 4, 4, 3, 16 * image_width),
            Err(Error::ImageShape)
        );
        assert_eq!(
            features_geometry(&c, 4, 4, 4, 16 * image_width - 1),
            Err(Error::ImageShape)
        );
        // a pixel length that matches neither the image nor the video width refuses
        assert_eq!(
            features_geometry(&c, 4, 4, 4, 16 * 2 * image_width - 1),
            Err(Error::ImageShape)
        );
        let mut bad = cfg();
        bad.video_temporal = 1;
        assert_eq!(
            features_geometry(&bad, 4, 4, 4, 16 * image_width),
            Err(Error::ImageShape)
        );
        let mut zero = cfg();
        zero.patch = 0;
        assert_eq!(features_geometry(&zero, 4, 4, 4, 0), Err(Error::ImageShape));
    }
}
