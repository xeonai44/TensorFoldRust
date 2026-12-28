//! LightOnOCR image bounds and projected spans on HIP; each image remains an
//! independent tower input.
//!
//! Host subset of `zig/src/families/lighton_ocr/backend/hip/vision.zig` (233
//! lines): `Limits`/`ImageShare` (shared with `hip_native`), `Span`, `Rows`,
//! `validate`, `intersect` and the three upstream host tests (invalid limits;
//! chunk-seam offsets; validation refusals). `For(Tower).encodeCancelable`,
//! the HIP tower and cancellation polling stay device/runtime gaps.

use crate::config::Config;
use crate::hip_native::Limits;
use crate::image;

pub use crate::hip_native::ImageShare;

/// One expanded image interval and the first BF16 feature row in its
/// stream's reserved buffer (`vision.zig:12  pub const Span`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub at: u32,
    pub tokens: u32,
    pub features: u64,
}

/// Intersected rows in a flattened prompt chunk (`vision.zig:13  pub const Rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub first: u32,
    pub rows: u32,
    pub features: u64,
}

/// One request image as `validate` reads it (upstream `lanes.stream.Image`,
/// keeping just the bounds fields the validator touches).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image<'a> {
    pub at: u32,
    pub tokens: u32,
    pub gh: u32,
    pub gw: u32,
    pub pixels: &'a [u8],
}

/// Why image validation refused a request (`vision.zig:27-36` errors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionError {
    BadImageLimits,
    TooManyImages,
    BadImagePatches,
    BadImageSpan,
    ImageTokensExceeded,
}

impl std::fmt::Display for VisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VisionError::BadImageLimits => "BadImageLimits",
            VisionError::TooManyImages => "TooManyImages",
            VisionError::BadImagePatches => "BadImagePatches",
            VisionError::BadImageSpan => "BadImageSpan",
            VisionError::ImageTokensExceeded => "ImageTokensExceeded",
        })
    }
}

impl std::error::Error for VisionError {}

/// Check every interval before encoding; the tower keeps odd patch edges
/// while the projector drops unmatched edges (`vision.zig:26  pub fn validate`).
///
/// # Errors
/// [`VisionError::TooManyImages`], [`VisionError::BadImagePatches`],
/// [`VisionError::BadImageSpan`] or [`VisionError::ImageTokensExceeded`].
pub fn validate(
    c: &Config,
    limits: Limits,
    images: &[Image<'_>],
    prompt_len: usize,
) -> Result<usize, VisionError> {
    if images.len() > limits.max_images as usize {
        return Err(VisionError::TooManyImages);
    }
    let mut count: usize = 0;
    let mut end: usize = 0;
    for im in images {
        if im.gh < 2
            || im.gw < 2
            || im.gh > 110
            || im.gw > 110
            || im.pixels.len() != im.gh as usize * im.gw as usize * c.patch_width() as usize
            || im.tokens != image::tokens(im.gh, im.gw)
        {
            return Err(VisionError::BadImagePatches);
        }
        let at = im.at as usize;
        let toks = im.tokens as usize;
        if at < end || at > prompt_len || toks > prompt_len - at {
            return Err(VisionError::BadImageSpan);
        }
        end = at + toks;
        count += toks;
        if count > limits.image_tokens as usize {
            return Err(VisionError::ImageTokensExceeded);
        }
    }
    Ok(count)
}

/// Clip an image to one prompt chunk, naming rows in the shared flattened
/// forward and advancing its feature pointer (`vision.zig:43  pub fn intersect`).
#[must_use]
pub fn intersect(
    span: Span,
    first: u32,
    end: u32,
    flat_first: u32,
    hidden: u32,
) -> Option<Rows> {
    let lo = u64::from(span.at).max(u64::from(first));
    let hi = (u64::from(span.at) + u64::from(span.tokens)).min(u64::from(end));
    if lo >= hi {
        return None;
    }
    Some(Rows {
        first: flat_first + (lo - u64::from(first)) as u32,
        rows: (hi - lo) as u32,
        features: span.features + (lo - u64::from(span.at)) * u64::from(hidden) * 2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    const SAMPLE: &str = include_str!("../fixtures/config.json");

    fn sample() -> Config {
        Config::parse(SAMPLE.as_bytes()).unwrap()
    }

    /// Mirrors `vision.zig:92` test "LightOnOCR HIP image reservations reject
    /// invalid limits".
    #[test]
    fn image_reservations_reject_invalid_limits() {
        let ok = Limits {
            image_tokens: 4096,
            max_images: 4,
            image_share: ImageShare::Request,
        };
        assert!(ok.check(8192).is_ok());
        for bad in [
            Limits { image_tokens: 0, ..ok },
            Limits { image_tokens: 8193, ..ok },
            Limits { max_images: 65, ..ok },
        ] {
            assert_eq!(
                Err(crate::hip_native::Error::BadImageLimits),
                bad.check(8192)
            );
        }
    }

    /// Mirrors `vision.zig:99` test "LightOnOCR HIP image intersections
    /// preserve offsets at chunk seams".
    #[test]
    fn image_intersections_preserve_offsets_at_chunk_seams() {
        let span = Span {
            at: 100,
            tokens: 300,
            features: 0x10000,
        };
        assert_eq!(
            Some(Rows {
                first: 50,
                rows: 28,
                features: 0x10000
            }),
            intersect(span, 64, 128, 14, 1024)
        );
        assert_eq!(
            Some(Rows {
                first: 7,
                rows: 128,
                features: 0x10000 + 28 * 2048
            }),
            intersect(span, 128, 256, 7, 1024)
        );
        assert_eq!(
            Some(Rows {
                first: 0,
                rows: 16,
                features: 0x10000 + 284 * 2048
            }),
            intersect(span, 384, 512, 0, 1024)
        );
        assert_eq!(None, intersect(span, 0, 100, 0, 1024));
        assert_eq!(None, intersect(span, 400, 500, 0, 1024));
    }

    /// Port-added: validation accepts a valid image interval and refuses too
    /// many images, bad patch dimensions, overlapping/past-prompt spans and
    /// token totals over the limit.
    #[test]
    fn validation_accepts_and_refuses_image_bounds() {
        let c = sample();
        let limits = Limits {
            image_tokens: 10,
            max_images: 2,
            image_share: ImageShare::Request,
        };
        let gh = 4u32;
        let gw = 4u32;
        let toks = image::tokens(gh, gw);
        let pixels = vec![0u8; gh as usize * gw as usize * c.patch_width() as usize];
        let good = Image {
            at: 2,
            tokens: toks,
            gh,
            gw,
            pixels: &pixels,
        };
        assert_eq!(Ok(toks as usize), validate(&c, limits, &[good], 64));
        // too many images
        assert_eq!(
            Err(VisionError::TooManyImages),
            validate(&c, limits, &[good, good, good], 64)
        );
        // bad patch geometry / pixel count
        let bad_geom = Image { gh: 1, ..good };
        assert_eq!(
            Err(VisionError::BadImagePatches),
            validate(&c, limits, &[bad_geom], 64)
        );
        let short_pixels = Image {
            pixels: &pixels[..pixels.len() - 1],
            ..good
        };
        assert_eq!(
            Err(VisionError::BadImagePatches),
            validate(&c, limits, &[short_pixels], 64)
        );
        let bad_tokens = Image { tokens: toks + 1, ..good };
        assert_eq!(
            Err(VisionError::BadImagePatches),
            validate(&c, limits, &[bad_tokens], 64)
        );
        // spans must be ordered, inside the prompt, and not exceed the token budget
        let over_prompt = Image { at: 63, ..good };
        assert_eq!(
            Err(VisionError::BadImageSpan),
            validate(&c, limits, &[over_prompt], 64)
        );
        let tight = Limits { image_tokens: toks - 1, ..limits };
        assert_eq!(
            Err(VisionError::ImageTokensExceeded),
            validate(&c, tight, &[good], 64)
        );
        let second = Image { at: 0, ..good };
        assert_eq!(
            Err(VisionError::BadImageSpan),
            validate(&c, limits, &[good, second], 64)
        );
        let two = Image { at: 2 + toks, ..good };
        let loose = Limits { image_tokens: toks * 2, ..limits };
        assert_eq!(
            Err(VisionError::TooManyImages),
            validate(&c, Limits { max_images: 1, ..loose }, &[good, two], 64)
        );
        assert_eq!(
            Ok(2 * toks as usize),
            validate(&c, loose, &[good, two], 64)
        );
    }
}
