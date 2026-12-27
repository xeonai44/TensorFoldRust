//! Qwen-VL image geometry: core/picture/patches over a checkpoint's processor
//! settings.
//!
//! Port of `zig/src/core/qwen_vl/geometry.zig` (85 lines) and its two tests.

use tensorfold_core::picture::Rgb;
use tensorfold_core::picture_patches as patches;

pub use patches::{problem, smart_resize, Error, Prepared, Size};

use super::config::Config;

/// An image's pixel bounds under a `max_tokens` budget: the processor's, its
/// most cut to that many tokens.
///
/// Upstream: `geometry.zig:14  pub fn bounds`.
#[must_use]
pub fn bounds(c: &Config, max_tokens: u32) -> [u64; 2] {
    patches::bounds(&c.patches(), max_tokens)
}

/// Bytes to patches: decoded as 0.6.6 decoded them (core/picture), resized as
/// torchvision does, cut in merge order.
///
/// Upstream: `geometry.zig:19  pub fn prepare`.
///
/// # Errors
/// The decoder's refusal, a zero token budget, or the aspect bound.
pub fn prepare(bytes: &[u8], c: &Config, max_tokens: u32) -> Result<Prepared, Error> {
    patches::prepare(bytes, &c.patches(), max_tokens)
}

/// RGB to patches; the hash covers the bytes' hash and the grid, so one
/// picture at two budgets is two images.
///
/// Upstream: `geometry.zig:24  pub fn prepareRgb`.
///
/// # Errors
/// A zero token budget or the aspect bound.
pub fn prepare_rgb(
    img: Rgb,
    bytes_hash: u64,
    c: &Config,
    max_tokens: u32,
) -> Result<Prepared, Error> {
    patches::prepare_rgb(img, bytes_hash, &c.patches(), max_tokens)
}

/// Patches in merge order (block row, block column, row, column), each
/// `[channel, frame, y, x]`, the frame repeated.
///
/// Upstream: `geometry.zig:29  pub fn patchify`.
#[must_use]
pub fn patchify(img: &Rgb, c: &Config) -> Vec<f32> {
    patches::patchify(img, &c.patches())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen_vl::config::{SAMPLE_CONFIG, SAMPLE_PREPROCESSOR, SAMPLE_PROCESSOR};

    fn sample_config() -> Config {
        Config::parse(
            SAMPLE_CONFIG,
            Some(SAMPLE_PREPROCESSOR),
            Some(SAMPLE_PROCESSOR),
        )
        .expect("parse")
        .expect("vision config")
    }

    /// Mirrors `geometry.zig:39` test "patches in merge order, each channel
    /// by frame by row by column, normalized".
    #[test]
    fn patches_in_merge_order_normalized() {
        let c = sample_config();
        // 64 x 32 pixels: a 4 x 2 patch grid, two merge blocks stacked; each
        // pixel's red is its patch's raster index
        let mut px = vec![0u8; 64 * 32 * 3];
        for y in 0..64usize {
            for x in 0..32usize {
                let at = (y * 32 + x) * 3;
                px[at] = ((y / 16) * 2 + x / 16) as u8;
                px[at + 1] = 255;
                px[at + 2] = 0;
            }
        }
        let out = patchify(
            &Rgb {
                width: 32,
                height: 64,
                pixels: px,
            },
            &c,
        );
        assert_eq!(8 * 1536, out.len());
        let red = [0u8, 1, 2, 3, 4, 5, 6, 7];
        for (n, &r) in red.iter().enumerate() {
            let p = &out[n * 1536..][..1536];
            let want: f32 = ((f64::from(r) * c.rescale) as f32 - 0.5) / 0.5;
            assert_eq!(want, p[0]); // channel 0, frame 0
            assert_eq!(want, p[256]); // channel 0, frame 1: the same image
            assert_eq!(1.0f32, p[512]); // green 255
            assert_eq!(-1.0f32, p[1024]); // blue 0
        }
    }

    /// Mirrors `geometry.zig:64` test "bounds follow the budget, and the hash
    /// names the grid".
    #[test]
    fn bounds_follow_budget_and_hash_names_grid() {
        let c = sample_config();
        assert_eq!([65536, 4096 * 1024], bounds(&c, 4096));
        assert_eq!([32 * 1024, 32 * 1024], bounds(&c, 32)); // under the processor's floor
        let px = vec![128u8; 96 * 64 * 3];
        let img = Rgb {
            width: 96,
            height: 64,
            pixels: px,
        };
        let grown = prepare_rgb(
            Rgb {
                width: img.width,
                height: img.height,
                pixels: img.pixels.clone(),
            },
            7,
            &c,
            4096,
        )
        .expect("grown");
        assert_eq!([14, 20, 70], [grown.gh, grown.gw, grown.tokens]);
        // under a tight budget the processor's floor rounds up past it, as
        // transformers' does: the server refuses that
        let tight = prepare_rgb(
            Rgb {
                width: img.width,
                height: img.height,
                pixels: img.pixels.clone(),
            },
            7,
            &c,
            16,
        )
        .expect("tight");
        assert_eq!(20, tight.tokens);
        let photo = Rgb {
            width: 640,
            height: 480,
            pixels: vec![9u8; 640 * 480 * 3],
        };
        let whole = prepare_rgb(
            Rgb {
                width: photo.width,
                height: photo.height,
                pixels: photo.pixels.clone(),
            },
            7,
            &c,
            4096,
        )
        .expect("whole");
        let cut = prepare_rgb(photo, 7, &c, 64).expect("cut");
        assert_eq!([300, 54], [whole.tokens, cut.tokens]);
        assert_ne!(whole.hash, cut.hash); // the same bytes on another grid are another image
        assert_eq!(
            Err(Error::ImageTooSmall),
            prepare_rgb(
                Rgb {
                    width: img.width,
                    height: img.height,
                    pixels: img.pixels,
                },
                7,
                &c,
                0
            )
        );
        assert_eq!(
            Some("its longer side is more than 200 times its shorter side"),
            problem(&Error::AspectRatio)
        );
    }
}
