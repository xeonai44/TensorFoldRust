//! Slow Qwen2VL image preparation and merge-ordered axial positions for dots.mocr.
//!
//! Port of `zig/src/families/dots_mocr/image.zig` (104 lines) and its host tests
//! (`config_test.zig`, `image_test.zig`).

use serde_json::Value;
use tensorfold_core::picture;
use tensorfold_core::picture_identity;
use tensorfold_core::picture_patches::{self, Patches};
use tensorfold_core::picture_resample;

use crate::config::{self, Config};
use crate::error::DotsError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageError {
    BadDotsConfig,
    UnsupportedDotsConfig,
    BadEos,
    Invalid,
    Oversized,
    Animated,
    CmykJpeg,
    NoJpegLibrary,
    JpegLibraryVersion,
    NoWebpLibrary,
    WebpLibraryVersion,
    OutOfMemory,
    ImageTooSmall,
    AspectRatio,
    DotsImageSize,
    DotsImageBudget,
    DotsGrid,
}

impl From<DotsError> for ImageError {
    fn from(e: DotsError) -> ImageError {
        match e {
            DotsError::BadDotsConfig => ImageError::BadDotsConfig,
            DotsError::UnsupportedDotsConfig => ImageError::UnsupportedDotsConfig,
            DotsError::BadEos => ImageError::BadEos,
        }
    }
}

impl From<picture::Error> for ImageError {
    fn from(e: picture::Error) -> ImageError {
        match e {
            picture::Error::Invalid => ImageError::Invalid,
            picture::Error::Oversized => ImageError::Oversized,
            picture::Error::Animated => ImageError::Animated,
            picture::Error::CmykJpeg => ImageError::CmykJpeg,
            picture::Error::NoJpegLibrary => ImageError::NoJpegLibrary,
            picture::Error::JpegLibraryVersion => ImageError::JpegLibraryVersion,
            picture::Error::NoWebpLibrary => ImageError::NoWebpLibrary,
            picture::Error::WebpLibraryVersion => ImageError::WebpLibraryVersion,
            picture::Error::OutOfMemory => ImageError::OutOfMemory,
        }
    }
}

impl From<picture_patches::Error> for ImageError {
    fn from(e: picture_patches::Error) -> ImageError {
        match e {
            picture_patches::Error::Picture(p) => ImageError::from(p),
            picture_patches::Error::ImageTooSmall => ImageError::ImageTooSmall,
            picture_patches::Error::AspectRatio => ImageError::AspectRatio,
        }
    }
}

impl std::fmt::Display for ImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ImageError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Processor {
    pub patches: Patches,
}

fn vector(o: &serde_json::Map<String, Value>, key: &str, positive: bool) -> Result<[f32; 3], ImageError> {
    let v = o.get(key).ok_or(ImageError::BadDotsConfig)?;
    let items = v.as_array().ok_or(ImageError::BadDotsConfig)?;
    if items.len() != 3 {
        return Err(ImageError::BadDotsConfig);
    }
    let mut out = [0f32; 3];
    for (x, dst) in items.iter().zip(out.iter_mut()) {
        let n = x.as_f64().ok_or(ImageError::BadDotsConfig)?;
        if !n.is_finite() || n.abs() > f64::from(f32::MAX) || (positive && n <= 0.0) {
            return Err(ImageError::BadDotsConfig);
        }
        *dst = n as f32;
        if positive && *dst == 0.0 {
            return Err(ImageError::BadDotsConfig);
        }
    }
    Ok(out)
}

impl Processor {
    /// Upstream: `image.zig:15  Processor.parse`.
    pub fn parse(text: &str, c: &Config) -> Result<Processor, ImageError> {
        let doc: Value = serde_json::from_str(text).map_err(|_| DotsError::BadDotsConfig)?;
        let o = doc.as_object().ok_or(ImageError::BadDotsConfig)?;
        config::expect_text(o, "image_processor_type", "Qwen2VLImageProcessor")?;
        config::expect_text(o, "processor_class", "DotsVLProcessor")?;
        if config::positive(o, "patch_size")? != c.vision.patch
            || config::positive(o, "merge_size")? != c.vision.merge
            || config::positive(o, "temporal_patch_size")? != 1
        {
            return Err(ImageError::UnsupportedDotsConfig);
        }
        for key in ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"] {
            if o.contains_key(key) {
                config::expect_bool(o, key, true)?;
            }
        }
        if o.contains_key("resample") && config::positive(o, "resample")? != 3 {
            return Err(ImageError::UnsupportedDotsConfig);
        }
        let rescale = if o.contains_key("rescale_factor") {
            config::number(o, "rescale_factor")?
        } else {
            1.0 / 255.0
        };
        if rescale != 1.0 / 255.0 {
            return Err(ImageError::UnsupportedDotsConfig);
        }
        let p = Patches {
            patch: c.vision.patch,
            temporal: 1,
            merge: c.vision.merge,
            min_pixels: u64::from(config::positive(o, "min_pixels")?),
            max_pixels: u64::from(config::positive(o, "max_pixels")?),
            rescale,
            mean: vector(o, "image_mean", false)?,
            std: vector(o, "image_std", true)?,
            resize: picture_resample::Kind::Pillow,
            fused: false,
        };
        let area = u64::from(p.factor()) * u64::from(p.factor());
        if p.min_pixels < area || p.min_pixels > p.max_pixels || p.max_pixels > picture::MAX_PIXELS {
            return Err(ImageError::UnsupportedDotsConfig);
        }
        Ok(Processor { patches: p })
    }

    /// Upstream: `image.zig:54  Processor.prepare`.
    pub fn prepare(
        &self,
        bytes: &[u8],
        max_tokens: u32,
    ) -> Result<picture_patches::Prepared, ImageError> {
        let rgb = picture::decode(bytes)?;
        self.prepare_rgb(
            rgb,
            picture_identity::of_bytes(0xd075, bytes),
            max_tokens,
        )
    }

    /// The slow processor refuses a side below one factor; a too-small token budget is
    /// an explicit refusal.
    /// Upstream: `image.zig:60  Processor.prepareRgb`.
    pub fn prepare_rgb(
        &self,
        rgb: picture::Rgb,
        bytes_hash: u64,
        max_tokens: u32,
    ) -> Result<picture_patches::Prepared, ImageError> {
        let factor = self.patches.factor();
        if rgb.height < factor as usize || rgb.width < factor as usize {
            return Err(ImageError::DotsImageSize);
        }
        picture::fits(rgb.width as u64, rgb.height as u64)?;
        if rgb.pixels.len() != rgb.width * rgb.height * 3 {
            return Err(ImageError::Invalid);
        }
        if max_tokens == 0 {
            return Err(ImageError::DotsImageBudget);
        }
        let result = picture_patches::prepare_rgb(rgb, bytes_hash, &self.patches, max_tokens)?;
        if result.gh == 0 || result.gw == 0 || result.tokens > max_tokens {
            return Err(ImageError::DotsImageBudget);
        }
        Ok(result)
    }
}

/// Each returned pair is `(y, x)`; groups of four patches feed one merger row.
/// Upstream: `image.zig:81  pub fn positions`.
pub fn positions(gh: u32, gw: u32, merge: u32) -> Result<Vec<[u32; 2]>, ImageError> {
    if merge == 0 || gh == 0 || gw == 0 || gh % merge != 0 || gw % merge != 0 {
        return Err(ImageError::DotsGrid);
    }
    let count = (gh as usize)
        .checked_mul(gw as usize)
        .ok_or(ImageError::DotsGrid)?;
    let mut out = vec![[0u32; 2]; count];
    fill_positions(&mut out, gh, gw, merge)?;
    Ok(out)
}

/// Upstream: `image.zig:90  pub fn fillPositions`.
pub fn fill_positions(
    out: &mut [[u32; 2]],
    gh: u32,
    gw: u32,
    merge: u32,
) -> Result<(), ImageError> {
    if merge == 0
        || gh == 0
        || gw == 0
        || gh % merge != 0
        || gw % merge != 0
        || out.len() != gh as usize * gw as usize
    {
        return Err(ImageError::DotsGrid);
    }
    let mut i = 0usize;
    for by in 0..gh / merge {
        for bx in 0..gw / merge {
            for dy in 0..merge {
                for dx in 0..merge {
                    out[i] = [by * merge + dy, bx * merge + dx];
                    i += 1;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, GENERATION, SAMPLE};
    use tensorfold_core::picture_normalize;
    use sha2::{Digest, Sha256};

    const PREPROCESSOR: &str = include_str!("../fixtures/preprocessor_config.json");

    fn processor() -> Processor {
        Processor::parse(PREPROCESSOR, &Config::parse(SAMPLE, GENERATION).unwrap()).unwrap()
    }

    fn pixel_hash(pixels: &[f32]) -> String {
        let mut hash = Sha256::new();
        for &v in pixels {
            hash.update(v.to_le_bytes());
        }
        hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Mirrors image_test.zig:24 "dots: processor pixels equal pinned Transformers 4.51.0
    /// for every reference image".
    #[test]
    fn processor_pixels_match_pinned_transformers_reference() {
        let manifest: Value =
            serde_json::from_str(include_str!("../fixtures/processor-reference.json")).unwrap();
        let p = processor();
        for case in manifest["cases"].as_array().unwrap() {
            let height = case["height"].as_u64().unwrap() as usize;
            let width = case["width"].as_u64().unwrap() as usize;
            let seed = case["seed"].as_u64().unwrap() as usize;
            let grid: Vec<u32> = case["grid"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let mut rgb = vec![0u8; height * width * 3];
            for y in 0..height {
                for x in 0..width {
                    for ch in 0..3 {
                        rgb[(y * width + x) * 3 + ch] =
                            ((7 * x + 13 * y + 50 * ch + (x * y) % 31 + seed) % 256) as u8;
                    }
                }
            }
            let prepared = p
                .prepare_rgb(
                    picture::Rgb {
                        width,
                        height,
                        pixels: rgb,
                    },
                    seed as u64,
                    14400,
                )
                .unwrap();
            assert_eq!(
                grid,
                vec![1, prepared.gh, prepared.gw]
            );
            assert_eq!(pixel_hash(&prepared.pixels), case["sha256"].as_str().unwrap());
        }
    }

    /// Mirrors image_test.zig:60 "dots: slow processor and axial positions keep the
    /// four-patch merge order".
    #[test]
    fn slow_processor_and_axial_positions_keep_merge_order() {
        let p = processor();
        assert_eq!(p.patches.resize, picture_resample::Kind::Pillow);
        assert!(!p.patches.fused);
        assert_eq!(p.patches.width(), 588);
        let coords = positions(2, 4, 2).unwrap();
        assert_eq!(
            coords,
            vec![
                [0, 0],
                [0, 1],
                [1, 0],
                [1, 1],
                [0, 2],
                [0, 3],
                [1, 2],
                [1, 3]
            ]
        );
        let mut rgb = vec![0u8; 56 * 84 * 3];
        for y in 0..56 {
            for x in 0..84 {
                for ch in 0..3 {
                    rgb[(y * 84 + x) * 3 + ch] = ((y / 14) * 4 + x / 14 + ch * 50) as u8;
                }
            }
        }
        let prepared = p
            .prepare_rgb(
                picture::Rgb {
                    height: 56,
                    width: 84,
                    pixels: rgb,
                },
                7,
                14400,
            )
            .unwrap();
        let pos = positions(prepared.gh, prepared.gw, 2).unwrap();
        let table = picture_normalize::table(
            picture_normalize::Mode::Unfused,
            p.patches.rescale,
            p.patches.mean,
            p.patches.std,
        );
        for (row, yx) in pos.iter().enumerate() {
            for ch in 0..3 {
                let value = yx[0] * 4 + yx[1] + ch * 50;
                for &v in &prepared.pixels[row * 588 + ch as usize * 196..][..196] {
                    assert_eq!(table[ch as usize][value as usize], v);
                }
            }
        }
    }

    /// Mirrors image_test.zig:89 "dots: reject incompatible preprocessing, malformed
    /// images and impossible grids".
    #[test]
    fn reject_incompatible_preprocessing_malformed_images_and_impossible_grids() {
        let c = Config::parse(SAMPLE, GENERATION).unwrap();
        let fast = PREPROCESSOR.replace("Qwen2VLImageProcessor", "Qwen2VLImageProcessorFast");
        assert_eq!(
            Processor::parse(&fast, &c).unwrap_err(),
            ImageError::UnsupportedDotsConfig
        );
        let p = processor();
        let rgb = picture::Rgb {
            height: 56,
            width: 56,
            pixels: vec![0u8; 56 * 56 * 3],
        };
        assert_eq!(
            p.prepare_rgb(rgb.clone(), 0, 0).unwrap_err(),
            ImageError::DotsImageBudget
        );
        assert_eq!(
            p.prepare_rgb(
                picture::Rgb {
                    height: 14,
                    width: 56,
                    pixels: vec![0u8; 56 * 56 * 3],
                },
                0,
                100
            )
            .unwrap_err(),
            ImageError::DotsImageSize
        );
        assert_eq!(
            p.prepare_rgb(
                picture::Rgb {
                    height: 56,
                    width: 56,
                    pixels: vec![0u8; 3],
                },
                0,
                100
            )
            .unwrap_err(),
            ImageError::Invalid
        );
        assert_eq!(positions(3, 4, 2), Err(ImageError::DotsGrid));
        assert_eq!(positions(2, 4, 0), Err(ImageError::DotsGrid));
        let one = p.prepare_rgb(rgb.clone(), 10, 100).unwrap();
        let two = p.prepare_rgb(rgb, 11, 100).unwrap();
        assert_ne!(one.hash, two.hash);
    }

    /// Mirrors image_test.zig:114 "dots: the processor refuses a page past 16 megapixels
    /// and passes one at the limit to the decoder" for the size check before decoding.
    #[test]
    fn processor_refuses_pages_past_16_megapixels_before_pixel_reads() {
        let p = processor();
        let rgb = picture::Rgb {
            height: 4096,
            width: 4097,
            pixels: vec![0u8; 3],
        };
        assert_eq!(
            p.prepare_rgb(rgb, 0, 16384).unwrap_err(),
            ImageError::Oversized
        );
    }
}
