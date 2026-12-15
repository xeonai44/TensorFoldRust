//! Image patch preparation from published model geometry and the project's
//! processor behavior tests.
//!
//! Port of `zig/src/core/picture/patches.zig` (157 lines): the geometry
//! record, the aspect-aware resize, the token bounds and the patchified,
//! normalized tensor.

use crate::picture::{self, Rgb};
use crate::picture_identity;
use crate::picture_resample::{self, Kind, View};

/// A model's image geometry and normalization.
///
/// Upstream: `patches.zig:5  pub const Patches`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Patches {
    pub patch: u32,
    pub temporal: u32,
    pub merge: u32,
    pub min_pixels: u64,
    pub max_pixels: u64,
    pub rescale: f64,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub resize: Kind,
    pub fused: bool,
}

impl Default for Patches {
    fn default() -> Patches {
        Patches {
            patch: 0,
            temporal: 0,
            merge: 0,
            min_pixels: 0,
            max_pixels: 0,
            rescale: 0.0,
            mean: [0.0; 3],
            std: [0.0; 3],
            resize: Kind::Pillow,
            fused: false,
        }
    }
}

impl Patches {
    /// A patch's three channels, every temporal frame.
    ///
    /// Upstream: `patches.zig:17  pub fn width`.
    pub fn width(&self) -> u32 {
        3 * self.temporal * self.patch * self.patch
    }

    /// The pixel side one patch grid unit covers.
    ///
    /// Upstream: `patches.zig:21  pub fn factor`.
    pub fn factor(&self) -> u32 {
        self.patch * self.merge
    }
}

/// A resized picture's size.
///
/// Upstream: `patches.zig:26  pub const Size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub h: u32,
    pub w: u32,
}

/// Why a picture could not be prepared.
///
/// Upstream: `patches.zig:27  pub const Error` (the picture's error set plus
/// two).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The decoder's refusal.
    Picture(picture::Error),
    /// No patch grid fits the token budget.
    ImageTooSmall,
    /// Past the aspect bound.
    AspectRatio,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Picture(e) => write!(f, "{e}"),
            Error::ImageTooSmall => f.write_str("image too small"),
            Error::AspectRatio => f.write_str("aspect ratio"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Picture(e) => Some(e),
            _ => None,
        }
    }
}

/// The prepared tensor and what it covers.
///
/// Upstream: `patches.zig:28  pub const Prepared`.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
}

/// How a resize may bend the geometry.
///
/// Upstream: `patches.zig:29  pub const Variant`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Variant {
    pub at_least_factor: bool,
    pub max_aspect: Option<f64>,
}

impl Default for Variant {
    fn default() -> Variant {
        Variant {
            at_least_factor: false,
            max_aspect: Some(200.0),
        }
    }
}

/// The words for a preparation refusal, when it has decoder-side words.
///
/// Upstream: `patches.zig:31  pub fn problem`.
pub fn problem(err: &Error) -> Option<&'static str> {
    match err {
        Error::AspectRatio => Some("its longer side is more than 200 times its shorter side"),
        Error::Picture(e) => picture::decoder_problem(*e),
        Error::ImageTooSmall => None,
    }
}

/// Upstream: `patches.zig:36  fn roundEven`.
fn round_even(value: f64) -> f64 {
    let lower = value.floor();
    let tail = value - lower;
    lower
        + if tail > 0.5 || (tail == 0.5 && lower.rem_euclid(2.0) != 0.0) {
            1.0
        } else {
            0.0
        }
}

/// The closest whole multiple of `factor` to the picture's size, inside the
/// pixel bounds.
///
/// Upstream: `patches.zig:42  pub fn smartResize`.
///
/// # Errors
/// [`Error::AspectRatio`] past the default 200:1 bound.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<Size, Error> {
    smart_resize_with(
        height,
        width,
        factor,
        min_pixels,
        max_pixels,
        Variant::default(),
    )
}

/// Upstream: `patches.zig:46  pub fn smartResizeWith`.
///
/// # Errors
/// [`Error::AspectRatio`] past the variant's bound.
pub fn smart_resize_with(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
    v: Variant,
) -> Result<Size, Error> {
    let h = height as f64;
    let w = width as f64;
    let unit = factor as f64;
    let minimum = min_pixels as f64;
    let maximum = max_pixels as f64;
    if let Some(limit) = v.max_aspect {
        if h.max(w) / h.min(w) > limit {
            return Err(Error::AspectRatio);
        }
    }
    let mut rows = round_even(h / unit) * unit;
    let mut cols = round_even(w / unit) * unit;
    if v.at_least_factor {
        rows = rows.max(unit);
        cols = cols.max(unit);
    }
    if rows * cols > maximum {
        let divisor = (h * w / maximum).sqrt();
        rows = (h / divisor / unit).floor() * unit;
        cols = (w / divisor / unit).floor() * unit;
    } else if rows * cols < minimum {
        let multiplier = (minimum / (h * w)).sqrt();
        rows = (h * multiplier / unit).ceil() * unit;
        cols = (w * multiplier / unit).ceil() * unit;
    }
    Ok(Size {
        h: rows.max(unit) as u32,
        w: cols.max(unit) as u32,
    })
}

/// The pixel bounds for a token budget: the configured minimum (never above
/// the ceiling) and the ceiling.
///
/// Upstream: `patches.zig:71  pub fn bounds`.
pub fn bounds(p: &Patches, max_tokens: u32) -> [u64; 2] {
    let unit = p.factor() as u64;
    let ceiling = p.max_pixels.min(max_tokens as u64 * unit * unit);
    [p.min_pixels.min(ceiling), ceiling]
}

/// Picture bytes prepared: decoded, resized, patchified and normalized.
///
/// Upstream: `patches.zig:77  pub fn prepare`.
///
/// # Errors
/// The decoder's refusal, a zero token budget, or the aspect bound.
pub fn prepare(bytes: &[u8], p: &Patches, max_tokens: u32) -> Result<Prepared, Error> {
    let rgb = picture::decode(bytes).map_err(Error::Picture)?;
    prepare_rgb(
        rgb,
        picture_identity::of_bytes(0x51e7, bytes),
        p,
        max_tokens,
    )
}

/// The same from oriented RGB.
///
/// Upstream: `patches.zig:83  pub fn prepareRgb`.
///
/// # Errors
/// A zero token budget or the aspect bound.
pub fn prepare_rgb(
    img: Rgb,
    bytes_hash: u64,
    p: &Patches,
    max_tokens: u32,
) -> Result<Prepared, Error> {
    if max_tokens == 0 {
        return Err(Error::ImageTooSmall);
    }
    let limits = bounds(p, max_tokens);
    let size = smart_resize(
        img.height as u32,
        img.width as u32,
        p.factor(),
        limits[0],
        limits[1],
    )?;
    let resized = picture_resample::resize(
        p.resize,
        View::of(&img.pixels, img.width, img.height),
        size.w as usize,
        size.h as usize,
    );
    let pixels = patchify(
        &Rgb {
            width: size.w as usize,
            height: size.h as usize,
            pixels: resized,
        },
        p,
    );
    let grid = [size.h / p.patch, size.w / p.patch];
    Ok(Prepared {
        pixels,
        gh: grid[0],
        gw: grid[1],
        tokens: grid[0] * grid[1] / (p.merge * p.merge),
        hash: picture_identity::with_grid(bytes_hash, grid),
    })
}

/// One byte normalized as the model wants it: fused divides the mean and the
/// spread by the rescale first.
///
/// Upstream: `patches.zig:100  fn normalized`.
fn normalized(value: u8, channel: usize, p: &Patches) -> f32 {
    if p.fused {
        let bias = (p.mean[channel] as f64 / p.rescale) as f32;
        let divisor = (p.std[channel] as f64 / p.rescale) as f32;
        let centered = value as f32 - bias;
        centered / divisor
    } else {
        let scaled = (value as f64 * p.rescale) as f32;
        let centered = scaled - p.mean[channel];
        centered / p.std[channel]
    }
}

/// The merged patch tensor: channel, then temporal frame, then the patch's
/// rows and columns, every merge block in order.
///
/// Upstream: `patches.zig:112  pub fn patchify`.
pub fn patchify(img: &Rgb, p: &Patches) -> Vec<f32> {
    let patch = p.patch as usize;
    let merge = p.merge as usize;
    let temporal = p.temporal as usize;
    let gh = img.height / patch;
    let gw = img.width / patch;
    let mut out = vec![0f32; gh * gw * p.width() as usize];
    let mut at = 0;
    for block_y in 0..gh / merge {
        for block_x in 0..gw / merge {
            for merge_y in 0..merge {
                for merge_x in 0..merge {
                    let top = (block_y * merge + merge_y) * patch;
                    let left = (block_x * merge + merge_x) * patch;
                    for channel in 0..3 {
                        for _ in 0..temporal {
                            for y in 0..patch {
                                for x in 0..patch {
                                    out[at] = normalized(
                                        img.pixels
                                            [((top + y) * img.width + left + x) * 3 + channel],
                                        channel,
                                        p,
                                    );
                                    at += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    /// LiquidAI/LFM3-VL-2B (c823fade)'s processor: Qwen-VL geometry at patch
    /// 16, torchvision's resize, fused mean and std.
    ///
    /// Upstream: `patches_test.zig:6  const lfm3_vl`.
    fn lfm3_vl() -> Patches {
        Patches {
            patch: 16,
            temporal: 2,
            merge: 2,
            min_pixels: 65536,
            max_pixels: 16777216,
            rescale: 0.00392156862745098,
            mean: [0.5; 3],
            std: [0.5; 3],
            resize: Kind::Torch,
            fused: true,
        }
    }

    /// (x * 7 + y * 13 + 50 c + (x y) mod 31 + seed) mod 256 at (y, x,
    /// channel c).
    ///
    /// Upstream: `patches_test.zig:20  fn synth`.
    fn synth(h: usize, w: usize, seed: usize) -> Vec<u8> {
        let mut out = vec![0u8; h * w * 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    out[(y * w + x) * 3 + c] =
                        ((x * 7 + y * 13 + c * 50 + (x * y) % 31 + seed) % 256) as u8;
                }
            }
        }
        out
    }

    /// The tensor's SHA-256 as the processor hashes it: every f32 as its
    /// little-endian bytes.
    fn hash(pixels: &[f32]) -> String {
        let bytes: Vec<u8> = pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// Upstream: `patches_test.zig:43  test "torchvision's resize and fused
    /// normalization give the processor's pixel_values, bit for bit"`. The
    /// pinned digests are transformers 5.19.0 / torchvision 0.29.0.
    #[test]
    fn torchvisions_resize_and_fused_normalization_give_the_processors_bits() {
        let cases = [
            (
                217usize,
                300usize,
                0usize,
                14u32,
                20u32,
                "53153c22eb4e065031bbdf4de0f038db37ef736a880e3438ac8e0d73f82dcea8",
            ),
            (
                37,
                1000,
                1,
                4,
                84,
                "ffeed836281b997e9f12e222714e9081d9baf8f24475e7be30038b3ca891dd9f",
            ),
            (
                900,
                1280,
                2,
                56,
                80,
                "7d2383e43dcd3442701d51525b550d484b56031cd8402013e36f68b440f88157",
            ),
            (
                513,
                511,
                3,
                32,
                32,
                "4b38bb33b85d99c5b8ba13bd9501488a10d1a53c7b6a6ff706b5ed6ae45173c5",
            ),
            (
                2000,
                3000,
                4,
                124,
                188,
                "10552216c2e4048734407caa729748e22666f297132e2dcd80ad4b0b62da093c",
            ),
        ];
        for (h, w, seed, gh, gw, sha) in cases {
            let px = synth(h, w, seed);
            let prepared = prepare_rgb(
                Rgb {
                    width: w,
                    height: h,
                    pixels: px,
                },
                0,
                &lfm3_vl(),
                1 << 20,
            )
            .expect("prepared");
            assert_eq!([gh, gw], [prepared.gh, prepared.gw], "{h}x{w}");
            assert_eq!(sha, hash(&prepared.pixels), "{h}x{w}");
        }
    }

    /// Upstream: `patches_test.zig:55  test "Pillow's resize or the unfused
    /// normalization each miss the processor's bits"`.
    #[test]
    fn pillow_or_unfused_each_miss_the_processors_bits() {
        let px = synth(217, 300, 0);
        let mut pillow = lfm3_vl();
        pillow.resize = Kind::Pillow;
        let mut unfused = lfm3_vl();
        unfused.fused = false;
        for settings in [pillow, unfused] {
            let prepared = prepare_rgb(
                Rgb {
                    width: 300,
                    height: 217,
                    pixels: px.clone(),
                },
                0,
                &settings,
                1 << 20,
            )
            .expect("prepared");
            assert_ne!(
                "53153c22eb4e065031bbdf4de0f038db37ef736a880e3438ac8e0d73f82dcea8",
                hash(&prepared.pixels)
            );
        }
    }

    /// Upstream: `patches.zig:132  test "smart_resize as the processor
    /// rounds, grows and shrinks"`.
    #[test]
    fn smart_resize_rounds_grows_and_shrinks() {
        // the gate pictures' sizes (h, w) at a 4,096-token budget, as
        // transformers' processor grids them
        let cases = [
            (900u32, 1280u32, Size { h: 896, w: 1280 }),
            (80, 1600, Size { h: 64, w: 1600 }), // 2.5 rounds to 2
            (700, 1225, Size { h: 704, w: 1216 }),
            (200, 120, Size { h: 352, w: 224 }), // under 65,536 pixels: grown
            (80, 360, Size { h: 128, w: 544 }),
            (64, 96, Size { h: 224, w: 320 }),
        ];
        for (h, w, want) in cases {
            assert_eq!(
                smart_resize(h, w, 32, 65536, 4096 * 1024),
                Ok(want),
                "{h}x{w}"
            );
        }
        // over the budget: the largest grid inside it
        let big = smart_resize(3000, 4000, 32, 65536, 256 * 1024).expect("resized");
        assert!((big.h as u64) * big.w as u64 <= 256 * 1024 && big.h % 32 == 0 && big.w % 32 == 0);
        assert_eq!(
            smart_resize(10, 2010, 32, 65536, 4096 * 1024),
            Err(Error::AspectRatio)
        );
        // LFM2-VL's variant: no aspect bound, a side at least one factor
        let lfm2 = Variant {
            at_least_factor: true,
            max_aspect: None,
        };
        assert_eq!(
            smart_resize_with(10, 2010, 32, 65536, 262144, lfm2),
            Ok(Size { h: 32, w: 3648 })
        );
        assert_eq!(round_even(2.5), 2.0);
        assert_eq!(round_even(3.5), 4.0);
        assert_eq!(round_even(2.75), 3.0);
    }
}
