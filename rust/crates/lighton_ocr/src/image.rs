//! LightOnOCR-3-1B image input: the checkpoint processor's resize and
//! normalization, raster patches and image tokens.
//!
//! Port of `zig/src/families/lighton_ocr/image.zig` (145 lines). The decoded
//! `Rgb` view borrows its samples; the core picture modules supply decode,
//! torch bicubic resize, fused normalization and identity hashing.

use crate::config::Config;
use serde_json::{Map, Value};
use tensorfold_core::picture::{self, Error as PictureError, Rgb as DecodedRgb};
use tensorfold_core::{picture_identity, picture_normalize, picture_resample};

/// Why an image or processor was refused (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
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
    ImageTokensExceeded,
    BadLightOnProcessor,
    UnsupportedLightOnProcessor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Invalid => "Invalid",
            Error::Oversized => "Oversized",
            Error::Animated => "Animated",
            Error::CmykJpeg => "CmykJpeg",
            Error::NoJpegLibrary => "NoJpegLibrary",
            Error::JpegLibraryVersion => "JpegLibraryVersion",
            Error::NoWebpLibrary => "NoWebpLibrary",
            Error::WebpLibraryVersion => "WebpLibraryVersion",
            Error::OutOfMemory => "OutOfMemory",
            Error::ImageTooSmall => "ImageTooSmall",
            Error::ImageTokensExceeded => "ImageTokensExceeded",
            Error::BadLightOnProcessor => "BadLightOnProcessor",
            Error::UnsupportedLightOnProcessor => "UnsupportedLightOnProcessor",
        })
    }
}

impl std::error::Error for Error {}

fn from_picture(e: PictureError) -> Error {
    match e {
        PictureError::Invalid => Error::Invalid,
        PictureError::Oversized => Error::Oversized,
        PictureError::Animated => Error::Animated,
        PictureError::CmykJpeg => Error::CmykJpeg,
        PictureError::NoJpegLibrary => Error::NoJpegLibrary,
        PictureError::JpegLibraryVersion => Error::JpegLibraryVersion,
        PictureError::NoWebpLibrary => Error::NoWebpLibrary,
        PictureError::WebpLibraryVersion => Error::WebpLibraryVersion,
        PictureError::OutOfMemory => Error::OutOfMemory,
    }
}

fn to_picture(e: Error) -> Option<PictureError> {
    Some(match e {
        Error::Invalid => PictureError::Invalid,
        Error::Oversized => PictureError::Oversized,
        Error::Animated => PictureError::Animated,
        Error::CmykJpeg => PictureError::CmykJpeg,
        Error::NoJpegLibrary => PictureError::NoJpegLibrary,
        Error::JpegLibraryVersion => PictureError::JpegLibraryVersion,
        Error::NoWebpLibrary => PictureError::NoWebpLibrary,
        Error::WebpLibraryVersion => PictureError::WebpLibraryVersion,
        Error::OutOfMemory => PictureError::OutOfMemory,
        _ => return None,
    })
}

/// A decoded RGB image view (upstream `core.picture.Rgb`).
#[derive(Clone, Copy, Debug)]
pub struct Rgb<'a> {
    pub width: usize,
    pub height: usize,
    pub pixels: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub h: u32,
    pub w: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
}

pub const PATCH: u32 = 14;
pub const MERGE: u32 = 2;
/// Each resized side is a multiple of one merged block: `patch_size` x
/// `spatial_merge_size` pixels.
pub const STEP: u32 = PATCH * MERGE;
pub const PATCH_WIDTH: u32 = 3 * PATCH * PATCH;
pub const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const SD: [f32; 3] = [0.26862954, 0.261_302_6, 0.275_777_1];
pub const RESCALE: f64 = 1.0 / 255.0;

/// Fit the longer side within `longest_edge` (aspect kept, sides floored),
/// then round each side up to `step`.
///
/// Upstream: `image.zig:27  pub fn targetSize`.
///
/// # Errors
/// [`Error::ImageTooSmall`] for a zero or over-1540 longest edge, or a side
/// that floors to zero.
pub fn target_size(height: u32, width: u32, longest_edge: u32) -> Result<Size, Error> {
    if longest_edge == 0 || longest_edge > 1540 {
        return Err(Error::ImageTooSmall);
    }
    let mut h = height;
    let mut w = width;
    let long = h.max(w);
    if long > longest_edge {
        // The scale is an f64 division; an exact integer ratio sizes some inputs differently (414 x 2520).
        let ratio = f64::from(long) / f64::from(longest_edge);
        h = (f64::from(h) / ratio).floor() as u32;
        w = (f64::from(w) / ratio).floor() as u32;
    }
    if h == 0 || w == 0 {
        return Err(Error::ImageTooSmall);
    }
    Ok(Size {
        h: round_up(h),
        w: round_up(w),
    })
}

fn round_up(n: u32) -> u32 {
    n.div_ceil(STEP) * STEP
}

/// Read the checkpoint's processor before advertising this fixed, qualified
/// processor implementation.
///
/// Upstream: `image.zig:46  pub fn validateProcessor`.
///
/// # Errors
/// The processor config refusals.
pub fn validate_processor(bytes: &[u8], c: &Config) -> Result<(), Error> {
    let doc: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadLightOnProcessor)?;
    let root = doc.as_object().ok_or(Error::BadLightOnProcessor)?;
    let proc = root
        .get("image_processor")
        .and_then(Value::as_object)
        .ok_or(Error::BadLightOnProcessor)?;
    let proc_type = proc
        .get("image_processor_type")
        .and_then(Value::as_str)
        .ok_or(Error::BadLightOnProcessor)?;
    if proc_type != "PixtralImageProcessorFast" && proc_type != "PixtralImageProcessor" {
        return Err(Error::UnsupportedLightOnProcessor);
    }
    integer(root, "patch_size", PATCH)?;
    integer(root, "spatial_merge_size", MERGE)?;
    string(root, "image_token", "<|image_pad|>")?;
    integer(proc, "patch_size", PATCH)?;
    integer(proc, "resample", 3)?;
    for key in ["do_convert_rgb", "do_resize", "do_rescale", "do_normalize"] {
        boolean(proc, key, true)?;
    }
    for key in ["do_center_crop", "do_pad"] {
        if let Some(value) = proc.get(key) {
            if !value.is_null() && value.as_bool() != Some(false) {
                return Err(Error::UnsupportedLightOnProcessor);
            }
        }
    }
    if let Some(value) = proc.get("data_format") {
        if value.as_str() != Some("channels_first") {
            return Err(Error::UnsupportedLightOnProcessor);
        }
    }
    for key in ["input_data_format", "pad_size", "crop_size"] {
        if let Some(value) = proc.get(key) {
            if !value.is_null() {
                return Err(Error::UnsupportedLightOnProcessor);
            }
        }
    }
    let size = proc
        .get("size")
        .and_then(Value::as_object)
        .ok_or(Error::BadLightOnProcessor)?;
    integer(size, "longest_edge", c.vision.side)?;
    if c.vision.patch != PATCH || c.merge != MERGE || c.vision.side != 1540 {
        return Err(Error::UnsupportedLightOnProcessor);
    }
    let rescale = number(proc.get("rescale_factor"))?;
    if rescale != RESCALE {
        return Err(Error::UnsupportedLightOnProcessor);
    }
    for (key, expected) in [("image_mean", MEAN), ("image_std", SD)] {
        let values = proc
            .get(key)
            .and_then(Value::as_array)
            .ok_or(Error::BadLightOnProcessor)?;
        if values.len() != 3 {
            return Err(Error::BadLightOnProcessor);
        }
        for (value, v) in values.iter().zip(expected) {
            if number(Some(value))? as f32 != v {
                return Err(Error::UnsupportedLightOnProcessor);
            }
        }
    }
    Ok(())
}

/// One image token per merged 2x2 block of patches; `target_size` makes both
/// grid sides even.
///
/// Upstream: `image.zig:92  pub fn tokens`.
#[must_use]
pub fn tokens(gh: u32, gw: u32) -> u32 {
    (gh / MERGE) * (gw / MERGE)
}

/// Bytes to prepared pixels (upstream `image.zig:96  pub fn prepare`).
///
/// # Errors
/// The image processor refusals.
pub fn prepare(bytes: &[u8], c: &Config, max_tokens: u32) -> Result<Prepared, Error> {
    let rgb: DecodedRgb = picture::decode(bytes).map_err(from_picture)?;
    let view = Rgb {
        width: rgb.width,
        height: rgb.height,
        pixels: &rgb.pixels,
    };
    prepare_rgb(&view, picture_identity::of_bytes(0x10c31, bytes), c, max_tokens)
}

/// Keep the processor's default resolution and refuse a budget below it, so a
/// budget cannot silently alter pixels.
///
/// Upstream: `image.zig:103  pub fn prepareRgb`.
///
/// # Errors
/// The image processor refusals.
pub fn prepare_rgb(
    rgb: &Rgb<'_>,
    bytes_hash: u64,
    c: &Config,
    max_tokens: u32,
) -> Result<Prepared, Error> {
    if c.vision.patch != PATCH || c.merge != MERGE || c.vision.side != 1540 {
        return Err(Error::UnsupportedLightOnProcessor);
    }
    if rgb.width > picture::MAX_SIDE as usize || rgb.height > picture::MAX_SIDE as usize {
        return Err(Error::Oversized);
    }
    picture::fits(rgb.width as u64, rgb.height as u64).map_err(from_picture)?;
    let expected_len = rgb
        .width
        .checked_mul(rgb.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or(Error::Invalid)?;
    if rgb.pixels.len() != expected_len {
        return Err(Error::Invalid);
    }
    let size = target_size(rgb.height as u32, rgb.width as u32, c.vision.side)?;
    let gh = size.h / PATCH;
    let gw = size.w / PATCH;
    let count = tokens(gh, gw);
    if count == 0 {
        return Err(Error::ImageTooSmall);
    }
    if count > max_tokens {
        return Err(Error::ImageTokensExceeded);
    }
    let resized = picture_resample::resize(
        picture_resample::Kind::Torch,
        picture_resample::View::of(rgb.pixels, rgb.width, rgb.height),
        size.w as usize,
        size.h as usize,
    );
    let lut = picture_normalize::table(picture_normalize::Mode::Fused, RESCALE, MEAN, SD);
    let patch_width = PATCH_WIDTH as usize;
    let patch = PATCH as usize;
    let mut out = vec![0f32; gh as usize * gw as usize * patch_width];
    for py in 0..gh as usize {
        for px in 0..gw as usize {
            for ch in 0..3usize {
                for y in 0..patch {
                    for x in 0..patch {
                        let v = resized
                            [((py * patch + y) * size.w as usize + px * patch + x) * 3 + ch];
                        out[(py * gw as usize + px) * patch_width
                            + (ch * patch + y) * patch
                            + x] = lut[ch][v as usize];
                    }
                }
            }
        }
    }
    Ok(Prepared {
        pixels: out,
        gh,
        gw,
        tokens: count,
        hash: picture_identity::with_grid(bytes_hash, [gh, gw]),
    })
}

/// Upstream: `image.zig:141  pub fn explain`.
#[must_use]
pub fn explain(err: Error) -> Option<&'static str> {
    match err {
        Error::ImageTooSmall => Some(
            "LightOnOCR needs each image side to keep at least one pixel when the longer side is scaled to 1540",
        ),
        Error::ImageTokensExceeded => Some(
            "the image exceeds this request's image-token budget at the checkpoint's resolution",
        ),
        Error::BadLightOnProcessor | Error::UnsupportedLightOnProcessor => {
            Some("this LightOnOCR image processor is unsupported")
        }
        other => to_picture(other).and_then(picture::decoder_problem),
    }
}

fn integer(o: &Map<String, Value>, key: &str, expected: u32) -> Result<(), Error> {
    let value = o.get(key).ok_or(Error::BadLightOnProcessor)?;
    let n = value.as_i64().ok_or(Error::BadLightOnProcessor)?;
    if n != i64::from(expected) {
        return Err(Error::UnsupportedLightOnProcessor);
    }
    Ok(())
}

fn string(o: &Map<String, Value>, key: &str, expected: &str) -> Result<(), Error> {
    let value = o.get(key).ok_or(Error::BadLightOnProcessor)?;
    let s = value.as_str().ok_or(Error::BadLightOnProcessor)?;
    if s != expected {
        return Err(Error::UnsupportedLightOnProcessor);
    }
    Ok(())
}

fn boolean(o: &Map<String, Value>, key: &str, expected: bool) -> Result<(), Error> {
    let value = o.get(key).ok_or(Error::BadLightOnProcessor)?;
    let b = value.as_bool().ok_or(Error::BadLightOnProcessor)?;
    if b != expected {
        return Err(Error::UnsupportedLightOnProcessor);
    }
    Ok(())
}

fn number(value: Option<&Value>) -> Result<f64, Error> {
    let v = value.ok_or(Error::BadLightOnProcessor)?;
    let n = match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadLightOnProcessor)?,
        _ => return Err(Error::BadLightOnProcessor),
    };
    if !n.is_finite() {
        return Err(Error::BadLightOnProcessor);
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SAMPLE;

    const PROCESSOR: &str = include_str!("../fixtures/processor_config.json");
    const SOLID_PNG: &[u8] = include_bytes!("../fixtures/solid.png");

    fn config() -> Config {
        Config::parse(SAMPLE.as_bytes()).unwrap()
    }

    /// Mirrors image_test.zig:8.
    #[test]
    fn lightonocr_resize_floors_the_longer_side_to_1540_then_rounds_each_side_up_to_28() {
        let cases: [[u32; 4]; 7] = [
            [1540, 1540, 1540, 1540],
            [1000, 2000, 784, 1540],
            [2000, 1000, 1540, 784],
            [900, 1280, 924, 1288],
            [29, 29, 56, 56],
            [1541, 1541, 1540, 1540],
            [28, 28, 28, 28],
        ];
        for c in cases {
            assert_eq!(
                target_size(c[0], c[1], 1540).unwrap(),
                Size { h: c[2], w: c[3] }
            );
        }
        assert_eq!(3025, tokens(110, 110));
        assert_eq!(1540, tokens(56, 110));
        assert_eq!(
            target_size(0, 100, 1540).unwrap_err(),
            Error::ImageTooSmall
        );
        assert_eq!(
            target_size(1, 1000000, 1540).unwrap_err(),
            Error::ImageTooSmall
        );
    }

    /// Mirrors image_test.zig:26.
    #[test]
    fn lightonocr_resize_equals_sizes_and_image_tokens_measured_from_the_checkpoint_processor() {
        // The full 1B processor (text and image) run as a black box: h, w, resized h, w, `<|image_pad|>` count.
        let cases: [[u32; 5]; 15] = [
            [33, 3388, 28, 1540, 55],
            [66, 6776, 28, 1540, 55],
            [162, 16632, 28, 1540, 55],
            [2047, 12460, 252, 1540, 495],
            [414, 2520, 252, 1540, 495],
            [18172, 177, 1540, 28, 55],
            [1, 1, 28, 28, 1],
            [10, 20, 28, 28, 1],
            [1, 1540, 28, 1540, 55],
            [3, 4620, 28, 1540, 55],
            [14000, 6500, 1540, 728, 1430],
            [15, 2000, 28, 1540, 55],
            [1000, 2000, 784, 1540, 1540],
            [900, 1280, 924, 1288, 1518],
            [29, 29, 56, 56, 4],
        ];
        for c in cases {
            let size = target_size(c[0], c[1], 1540).unwrap();
            assert_eq!(Size { h: c[2], w: c[3] }, size);
            assert_eq!(c[4], tokens(size.h / PATCH, size.w / PATCH));
        }
        // The processor refuses these: the shorter side floors to zero.
        for c in [[1u32, 1541], [1541, 1], [2, 3081], [3, 4621]] {
            assert_eq!(
                target_size(c[0], c[1], 1540).unwrap_err(),
                Error::ImageTooSmall
            );
        }
    }

    /// Mirrors image_test.zig:51.
    #[test]
    fn lightonocr_processor_settings_match_the_published_checkpoint_and_reject_incompatible_arithmetic()
     {
        let c = config();
        validate_processor(PROCESSOR.as_bytes(), &c).unwrap();
        let changes: [(&str, &str); 10] = [
            ("\"patch_size\": 14", "\"patch_size\": 16"),
            ("\"longest_edge\": 1540", "\"longest_edge\": 1024"),
            ("\"resample\": 3", "\"resample\": 2"),
            ("\"do_normalize\": true", "\"do_normalize\": false"),
            ("\"do_center_crop\": null", "\"do_center_crop\": true"),
            ("\"do_pad\": null", "\"do_pad\": true"),
            ("\"channels_first\"", "\"channels_last\""),
            (
                "\"PixtralImageProcessorFast\"",
                "\"Qwen2VLImageProcessor\"",
            ),
            ("0.48145466", "0.5"),
            ("\"<|image_pad|>\"", "\"<image>\""),
        ];
        for (from, to) in changes {
            let changed = PROCESSOR.replace(from, to);
            assert_eq!(
                validate_processor(changed.as_bytes(), &c).unwrap_err(),
                Error::UnsupportedLightOnProcessor,
                "edit {from:?} -> {to:?}"
            );
        }
        assert_eq!(
            validate_processor(b"[]", &c).unwrap_err(),
            Error::BadLightOnProcessor
        );
    }

    /// Raster-ordered patch colors distinguish row order from Qwen's block/merge order without depending on resize.
    fn pixels() -> [u8; 56 * 56 * 3] {
        let mut rgb = [0u8; 56 * 56 * 3];
        for y in 0..56 {
            for x in 0..56 {
                for ch in 0..3 {
                    rgb[(y * 56 + x) * 3 + ch] =
                        ((y / 14 * 4 + x / 14) * 13 + ch * 9) as u8;
                }
            }
        }
        rgb
    }

    /// Mirrors image_test.zig:86.
    #[test]
    fn lightonocr_patches_stay_raster_ordered_and_channel_first() {
        let rgb = pixels();
        let p = prepare_rgb(
            &Rgb {
                height: 56,
                width: 56,
                pixels: &rgb,
            },
            11,
            &config(),
            4,
        )
        .unwrap();
        assert_eq!(4, p.gh);
        assert_eq!(4, p.gw);
        assert_eq!(4, p.tokens);
        assert_eq!(16 * 588, p.pixels.len());
        for patch_index in 0..16usize {
            for ch in 0..3usize {
                let value = (patch_index * 13 + ch * 9) as f32;
                let by: f32 = (f64::from(MEAN[ch]) / RESCALE) as f32;
                let scale: f32 = (f64::from(SD[ch]) / RESCALE) as f32;
                let expected = (value - by) / scale;
                assert_eq!(expected, p.pixels[patch_index * 588 + ch * 196]);
                assert_eq!(
                    expected,
                    p.pixels[patch_index * 588 + ch * 196 + 195]
                );
            }
        }
    }

    /// Mirrors image_test.zig:106.
    #[test]
    fn lightonocr_refuses_too_few_image_tokens_and_never_changes_resolution_to_fit() {
        let rgb = pixels();
        let c = config();
        assert_eq!(
            prepare_rgb(
                &Rgb {
                    height: 56,
                    width: 56,
                    pixels: &rgb
                },
                11,
                &c,
                3
            )
            .unwrap_err(),
            Error::ImageTokensExceeded
        );
        assert_eq!(
            prepare_rgb(
                &Rgb {
                    height: 56,
                    width: 56,
                    pixels: &rgb
                },
                11,
                &c,
                0
            )
            .unwrap_err(),
            Error::ImageTokensExceeded
        );
        let thin = vec![0u8; 1541 * 3];
        assert_eq!(
            prepare_rgb(
                &Rgb {
                    height: 1,
                    width: 1541,
                    pixels: &thin
                },
                11,
                &c,
                4096
            )
            .unwrap_err(),
            Error::ImageTooSmall
        );
        let tiny = vec![0u8; 14 * 28 * 3];
        assert_eq!(
            prepare_rgb(
                &Rgb {
                    height: 56,
                    width: 56,
                    pixels: &tiny
                },
                11,
                &c,
                4096
            )
            .unwrap_err(),
            Error::Invalid
        );
        assert_eq!(
            prepare_rgb(
                &Rgb {
                    height: usize::MAX,
                    width: usize::MAX,
                    pixels: &tiny
                },
                11,
                &c,
                4096
            )
            .unwrap_err(),
            Error::Oversized
        );
    }

    /// Mirrors image_test.zig:122.
    #[test]
    fn lightonocr_identity_separates_image_bytes_and_grids_while_equal_budgets_keep_the_same_image()
    {
        let rgb = pixels();
        let c = config();
        let source = Rgb {
            height: 56,
            width: 56,
            pixels: &rgb,
        };
        let first = prepare_rgb(&source, 11, &c, 4).unwrap();
        let same = prepare_rgb(&source, 11, &c, 4096).unwrap();
        let other = prepare_rgb(&source, 12, &c, 4096).unwrap();
        assert_eq!(first.hash, same.hash);
        assert_ne!(first.hash, other.hash);
        assert_eq!(first.pixels, same.pixels);
        assert!(first.hash < 1 << 62);
    }

    /// Mirrors image_test.zig:151 (Zig's allocator failure walk has no
    /// Rust equivalent; repeated preparation is its port-added stand-in).
    #[test]
    fn lightonocr_image_preparation_is_repeatable_and_allocator_failure_is_not_applicable() {
        let rgb = pixels();
        let c = config();
        for _ in 0..3 {
            let p = prepare_rgb(
                &Rgb {
                    height: 42,
                    width: 56,
                    pixels: &rgb[..42 * 56 * 3],
                },
                11,
                &c,
                4096,
            )
            .unwrap();
            assert!(!p.pixels.is_empty());
        }
    }

    /// Mirrors image_test.zig:157.
    #[test]
    fn lightonocr_decodes_encoded_rgb_images_and_rejects_invalid_encoded_bytes() {
        let c = config();
        let p = prepare(SOLID_PNG, &c, 1).unwrap();
        assert_eq!(2, p.gh);
        assert_eq!(2, p.gw);
        assert_eq!(1, p.tokens);
        assert_eq!(4 * 588, p.pixels.len());
        assert_eq!(prepare(b"not an image", &c, 4096).unwrap_err(), Error::Invalid);
    }
}

#[cfg(test)]
mod pixels_tests {
    use super::*;
    use crate::config::SAMPLE;
    use sha2::{Digest, Sha256};

    /// Rows "h w CxHxW sha256" from `tools/zig/lighton_ocr_pixels.py`: the
    /// processor's CHW f32 pixels.
    const EXPECTED: &str = include_str!("../fixtures/processor_pixels.txt");

    /// `page` in `tools/zig/lighton_ocr_pixels.py`: gradients plus hashed
    /// noise, in wrapping u32 arithmetic.
    fn page(h: u32, w: u32) -> Vec<u8> {
        let mut rgb = vec![0u8; h as usize * w as usize * 3];
        for y in 0..h {
            for x in 0..w {
                let gy: i64 = (y * 255 / (h - 1).max(1)) as i64;
                let gx: i64 = (x * 255 / (w - 1).max(1)) as i64;
                let base = [((gy + gx) / 2), (gy - gx).abs(), 255 - (gy * 7 + gx * 3) / 10];
                for ch in 0..3usize {
                    let mut k: u32 = (y.wrapping_mul(w).wrapping_add(x))
                        .wrapping_mul(3)
                        .wrapping_add(ch as u32);
                    k = k.wrapping_mul(0x9E37_79B1);
                    k ^= k >> 15;
                    k = k.wrapping_mul(0x85EB_CA6B);
                    k ^= k >> 13;
                    let noise: i64 = (k & 63) as i64 - 32;
                    rgb[(y as usize * w as usize + x as usize) * 3 + ch] =
                        (base[ch] + noise).clamp(0, 255) as u8;
                }
            }
        }
        rgb
    }

    /// Mirrors pixels_test.zig:35.
    #[test]
    fn lightonocr_prepared_pixels_equal_the_1b_processors_bytes_on_40_pages() {
        let c = Config::parse(SAMPLE.as_bytes()).unwrap();
        let mut rows = 0usize;
        for line in EXPECTED.lines() {
            if line.is_empty() {
                continue;
            }
            rows += 1;
            let mut cols = line.split(' ');
            let h: u32 = cols.next().unwrap().parse().unwrap();
            let w: u32 = cols.next().unwrap().parse().unwrap();
            let shape = cols.next().unwrap();
            let want = cols.next().unwrap();
            let pixels = page(h, w);
            let p = prepare_rgb(
                &Rgb {
                    height: h as usize,
                    width: w as usize,
                    pixels: &pixels,
                },
                11,
                &c,
                1 << 20,
            )
            .unwrap();
            let big_h = p.gh * PATCH;
            let big_w = p.gw * PATCH;
            assert_eq!(format!("3x{big_h}x{big_w}"), shape);
            let mut chw = vec![0f32; 3 * big_h as usize * big_w as usize];
            for py in 0..p.gh as usize {
                for px in 0..p.gw as usize {
                    for ch in 0..3usize {
                        for y in 0..PATCH as usize {
                            for x in 0..PATCH as usize {
                                let from = (py * p.gw as usize + px) * PATCH_WIDTH as usize
                                    + (ch * PATCH as usize + y) * PATCH as usize
                                    + x;
                                chw[(ch * big_h as usize + py * PATCH as usize + y)
                                    * big_w as usize
                                    + px * PATCH as usize
                                    + x] = p.pixels[from];
                            }
                        }
                    }
                }
            }
            let mut bytes = Vec::with_capacity(chw.len() * 4);
            for v in &chw {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let digest = Sha256::digest(&bytes);
            let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(want, hex, "page {rows} ({h}x{w})");
        }
        assert_eq!(40, rows);
    }
}
