//! An image's bytes to GLM5-Next vision patches as TensorFold 0.6.6's
//! `--vision` made them (Pillow, then mlx-vlm).
//!
//! Port of `zig/src/families/glm/image_core.zig` (124 lines, the host half
//! the family's `image.zig` re-exports) with both upstream `image.zig` tests
//! mirrored.

use tensorfold_core::picture::{self, Rgb};
use tensorfold_core::picture_identity;
use tensorfold_core::picture_normalize::{self, Mode};
use tensorfold_core::picture_resample::{self, Kind, View};

use crate::vision_config as vision;

/// One image ready for the tower: its patches, its patch grid and its
/// tokens (gh * gw / 4).
///
/// Upstream: `image_core.zig:5  pub const Prepared`.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
}

/// Why an image refused (`image_core.zig:16`, a token budget too small).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ImageTooSmall,
    Picture(picture::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::ImageTooSmall => f.write_str("ImageTooSmall"),
            Error::Picture(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

/// The words for a refusal the server cannot word: the JPEG library this
/// machine lacks, or a CMYK JPEG (`image_core.zig:72`).
#[must_use]
pub fn decoder_problem(err: &Error) -> Option<&'static str> {
    match err {
        Error::Picture(e) => picture::decoder_problem(*e),
        Error::ImageTooSmall => None,
    }
}

/// The padded canvas and the content's size inside it.
///
/// Upstream: `image_core.zig:19  pub const Geometry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub target_h: u32,
    pub target_w: u32,
    pub content_h: u32,
    pub content_w: u32,
}

fn align_up(v: u64, f: u64) -> u64 {
    v.div_ceil(f) * f
}

/// smart_resize and _resize_geometry: the padded canvas under `max_tokens`
/// (at least `min_tokens`), the content size.
///
/// Upstream: `image_core.zig:25  pub fn geometry`.
///
/// # Errors
/// [`Error::ImageTooSmall`] for a zero minimum or a ceiling below it.
pub fn geometry(h: u32, w: u32, min_tokens: u32, max_tokens: u32) -> Result<Geometry, Error> {
    let factor: u64 = u64::from(vision::PATCH * vision::MERGE);
    let frames: u64 = u64::from(vision::TEMPORAL);
    let per_token = frames * factor * factor;
    let min_px = u64::from(min_tokens) * per_token;
    let max_px = u64::from(max_tokens) * per_token;
    if min_tokens == 0 || max_tokens < min_tokens {
        return Err(Error::ImageTooSmall);
    }
    let hh = u64::from(h);
    let ww = u64::from(w);
    let mut ah = align_up(hh, factor);
    let mut aw = align_up(ww, factor);
    let mut pixels = frames * ah * aw;
    if pixels < min_px {
        let scale = (min_px as f64 / (frames * hh * ww) as f64).sqrt();
        ah = align_up(1u64.max((hh as f64 * scale).ceil() as u64), factor);
        aw = align_up(1u64.max((ww as f64 * scale).ceil() as u64), factor);
        pixels = frames * ah * aw;
    }
    if pixels > max_px {
        if max_px < frames * factor * factor {
            return Err(Error::ImageTooSmall);
        }
        let mut best = [factor, factor];
        let mut low: i64 = 1;
        let mut high: i64 = i64::from(h);
        while low <= high {
            let ch = (low + high).div_euclid(2) as u64;
            let cw = 1u64.max(ww * ch / hh);
            let cand = [align_up(ch, factor), align_up(cw, factor)];
            if frames * cand[0] * cand[1] <= max_px {
                best = cand;
                low = ch as i64 + 1;
            } else {
                high = ch as i64 - 1;
            }
        }
        ah = best[0];
        aw = best[1];
    }
    let mut scale = (ah as f64 / hh as f64).min(aw as f64 / ww as f64);
    if frames * hh * ww >= min_px {
        scale = 1.0f64.min(scale);
    }
    let chf = (hh as f64 * scale).floor() as u64;
    let cwf = (ww as f64 * scale).floor() as u64;
    Ok(Geometry {
        target_h: ah as u32,
        target_w: aw as u32,
        content_h: 1u32.max(ah.min(chf) as u32),
        content_w: 1u32.max(aw.min(cwf) as u32),
    })
}

/// The resized content padded black, scaled, normalized, cut into 2x2
/// windows of 14x14 patches, row-major.
///
/// Upstream: `image_core.zig:79  pub fn patchify`.
#[must_use]
pub fn patchify(content: &Rgb, g: Geometry, mean: [f32; 3], sd: [f32; 3]) -> Vec<f32> {
    let patch = vision::PATCH;
    let merge = vision::MERGE;
    let gh = g.target_h / patch;
    let gw = g.target_w / patch;
    let mut out = vec![0f32; gh as usize * gw as usize * vision::PATCH_WIDTH as usize];
    let lut = picture_normalize::table(Mode::RescaleF32, 1.0 / 255.0, mean, sd);
    let mut row: usize = 0;
    for wy in 0..gh / merge {
        for wx in 0..gw / merge {
            for my in 0..merge {
                for mx in 0..merge {
                    let py0 = (wy * merge + my) * patch;
                    let px0 = (wx * merge + mx) * patch;
                    let dst = &mut out[row * vision::PATCH_WIDTH as usize
                        ..(row + 1) * vision::PATCH_WIDTH as usize];
                    for ch in 0..3usize {
                        for t in 0..vision::TEMPORAL {
                            for dy in 0..patch {
                                for dx in 0..patch {
                                    let y = py0 + dy;
                                    let x = px0 + dx;
                                    let v: u8 = if (y as usize) < content.height
                                        && (x as usize) < content.width
                                    {
                                        content.pixels
                                            [((y as usize * content.width + x as usize) * 3) + ch]
                                    } else {
                                        0
                                    };
                                    let at = ((ch * vision::TEMPORAL as usize + t as usize)
                                        * patch as usize
                                        + dy as usize)
                                        * patch as usize
                                        + dx as usize;
                                    dst[at] = lut[ch][v as usize];
                                }
                            }
                        }
                    }
                    row += 1;
                }
            }
        }
    }
    out
}

/// Bytes to patches: decoded as 0.6.6 decoded them, sized for `max_tokens`,
/// resized, padded and cut.
///
/// Upstream: `image_core.zig:99  pub fn prepare`.
///
/// # Errors
/// [`Error::Picture`] from the decoder or [`Error::ImageTooSmall`].
pub fn prepare(
    bytes: &[u8],
    c: &vision::Config,
    max_tokens: u32,
) -> Result<Prepared, Error> {
    let img = picture::decode(bytes).map_err(Error::Picture)?;
    prepare_rgb(
        &img,
        picture_identity::of_bytes(0x1a6e, bytes),
        c,
        max_tokens,
    )
}

/// RGB to patches (Pillow's bicubic resize, the padded canvas cut); the
/// hash covers the bytes and the grid.
///
/// Upstream: `image_core.zig:106  pub fn prepareRgb`.
///
/// # Errors
/// [`Error::ImageTooSmall`] or the aspect bound from geometry.
pub fn prepare_rgb(
    img: &Rgb,
    bytes_hash: u64,
    c: &vision::Config,
    max_tokens: u32,
) -> Result<Prepared, Error> {
    let g = geometry(
        img.height as u32,
        img.width as u32,
        c.min_tokens.min(max_tokens),
        max_tokens,
    )?;
    let resized = picture_resample::resize(
        Kind::Pillow,
        View::of(&img.pixels, img.width, img.height),
        g.content_w as usize,
        g.content_h as usize,
    );
    let content = Rgb {
        width: g.content_w as usize,
        height: g.content_h as usize,
        pixels: resized,
    };
    let pixels = patchify(&content, g, c.mean, c.std);
    let grid = [g.target_h / vision::PATCH, g.target_w / vision::PATCH];
    Ok(Prepared {
        pixels,
        gh: grid[0],
        gw: grid[1],
        tokens: grid[0] * grid[1] / vision::PATCHES_PER_TOKEN,
        hash: picture_identity::with_grid(bytes_hash, grid),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_follows_smart_resize() {
        // upstream image.zig:17
        // the reference dumps' grids: 517x389 pads to 532x392 unscaled; 96x96
        // grows to 112; 20x15 to the 16-token floor
        assert_eq!(
            geometry(389, 517, 16, 4096).unwrap(),
            Geometry {
                target_h: 392,
                target_w: 532,
                content_h: 389,
                content_w: 517
            }
        );
        assert_eq!(
            geometry(96, 96, 16, 4096).unwrap(),
            Geometry {
                target_h: 112,
                target_w: 112,
                content_h: 112,
                content_w: 112
            }
        );
        let tiny = geometry(15, 20, 16, 4096).unwrap();
        assert_eq!(8 * 14, tiny.target_h);
        assert_eq!(10 * 14, tiny.target_w);
        // a large image under a small budget: the canvas fits it
        let big = geometry(1500, 2000, 16, 256).unwrap();
        assert!(u64::from(big.target_h) * u64::from(big.target_w) * 2 <= 256 * 2 * 28 * 28);
        assert!(big.content_h <= big.target_h && big.content_w <= big.target_w);
    }

    #[test]
    fn the_hash_names_the_grid_one_picture_at_two_budgets_is_two_images_to_the_cache_at_one_budget_the_same() {
        // upstream image.zig:30
        let c = vision::Config {
            image_token: 1,
            image_start: 2,
            image_end: 3,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            min_tokens: 16,
            max_tokens: 4096,
            ..vision::Config::default()
        };
        let pixels = vec![9u8; 640 * 480 * 3];
        let photo = Rgb {
            width: 640,
            height: 480,
            pixels,
        };
        let whole = prepare_rgb(&photo, 7, &c, 4096).unwrap();
        let cut = prepare_rgb(&photo, 7, &c, 64).unwrap();
        let again = prepare_rgb(&photo, 7, &c, 4096).unwrap();
        assert!(whole.tokens > cut.tokens);
        assert_ne!(whole.hash, cut.hash);
        assert_eq!(whole.hash, again.hash);
    }
}
