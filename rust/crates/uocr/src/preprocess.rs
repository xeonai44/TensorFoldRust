//! A page to the encoder's views as the publisher's processor makes them:
//! the 1024 letterbox and gundam's 640 tiles.
//!
//! Port of `zig/src/families/uocr/preprocess.zig` (177 lines). The raw picture
//! decoders for JPEG/WebP come through core's codec seam; see [`decode`].

use tensorfold_core::picture::{self, Limits, Samples};
use tensorfold_core::picture_png;
use tensorfold_core::picture_resample::{Kind, View, resize};

use crate::config as cfg;
use crate::resize::bf16;

/// Fewest and most tiles a gundam page splits into.
/// Upstream: `preprocess.zig:9` .. `preprocess.zig:11`.
pub const MIN_TILES: usize = 2;
pub const MAX_TILES: usize = 16;
const PAD_GRAY: u8 = 127;

/// A page's views: the global one [3, 1024, 1024] and `across` x `down`
/// tiles [3, 640, 640] each (none when 1 x 1).
/// Upstream: `preprocess.zig:14  pub const Views`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Views {
    pub global: Vec<u16>,
    pub tiles: Vec<u16>,
    pub across: usize,
    pub down: usize,
}

impl Views {
    /// Upstream: `preprocess.zig:20  pub fn tileCount`.
    #[must_use]
    pub fn tile_count(&self) -> usize {
        if self.across * self.down > 1 {
            self.across * self.down
        } else {
            0
        }
    }

    /// Upstream: `preprocess.zig:24  pub fn tile`.
    #[must_use]
    pub fn tile(&self, i: usize) -> &[u16] {
        let n = 3 * cfg::TILE_SIZE * cfg::TILE_SIZE;
        &self.tiles[i * n..i * n + n]
    }

    /// The page's image tokens: the global block and separator, and the tiles' rows with their newlines.
    /// Upstream: `preprocess.zig:30  pub fn tokens`.
    #[must_use]
    pub fn tokens(&self) -> usize {
        let g = cfg::side(cfg::BASE_SIZE);
        let t = cfg::side(cfg::TILE_SIZE);
        g * (g + 1)
            + 1
            + if self.tile_count() > 0 {
                (t * self.across + 1) * (t * self.down)
            } else {
                0
            }
    }
}

/// RGB rows as Pillow's convert('RGB') gives them: alpha dropped, never
/// composited, no EXIF transpose.
/// Upstream: `preprocess.zig:44  pub fn rgbOf`.
///
/// # Errors
/// [`picture::Error::Invalid`] when the samples are shorter than their header says.
pub fn rgb_of(s: &Samples) -> Result<Vec<u8>, picture::Error> {
    if s.channels < 3 || s.data.len() < s.width * s.height * s.channels {
        return Err(picture::Error::Invalid);
    }
    let mut out = vec![0u8; s.width * s.height * 3];
    for i in 0..s.width * s.height {
        let src = i * s.channels;
        out[i * 3..i * 3 + 3].copy_from_slice(&s.data[src..src + 3]);
    }
    Ok(out)
}

/// A decoded page: RGB rows.
/// Upstream: `preprocess.zig:51  pub const Page`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

/// A PNG, JPEG or WebP file's page, taken as `Image.open(...).convert('RGB')` takes it.
/// Upstream: `preprocess.zig:63  pub fn decode`.
///
/// Gap: core's raw PNG decoder is used here; JPEG and WebP raw sample decoding
/// lives behind core's [`picture::Codec`] seam and is refused as
/// [`picture::Error::Invalid`] by this host slice.
///
/// # Errors
/// The picture decoder's refusal.
pub fn decode(bytes: &[u8]) -> Result<Page, picture::Error> {
    match picture::sniff(bytes) {
        picture::Format::Png => {
            let s = picture_png::decode_with_limits(bytes, Limits::default())?;
            Ok(Page {
                rgb: rgb_of(&s)?,
                width: s.width,
                height: s.height,
            })
        }
        picture::Format::Jpeg | picture::Format::Webp | picture::Format::Unknown => {
            Err(picture::Error::Invalid)
        }
    }
}

/// Python's round(): halves to even.
/// Upstream: `preprocess.zig:75  fn roundEven`.
#[must_use]
pub fn round_even(x: f64) -> usize {
    let f = x.floor();
    let d = x - f;
    let r = if d > 0.5 {
        f + 1.0
    } else if d < 0.5 || f.rem_euclid(2.0) == 0.0 {
        f
    } else {
        f + 1.0
    };
    r as usize
}

/// ToTensor and Normalize(0.5, 0.5) in float32, then bf16: [3, side, side] from packed RGB rows.
fn normalize(rgb: &[u8], side: usize, out: &mut [u16]) {
    for p in 0..side * side {
        for c in 0..3 {
            let x = f32::from(rgb[p * 3 + c]) / 255.0;
            out[c * side * side + p] = bf16((x - 0.5) / 0.5);
        }
    }
}

/// The tile grid dynamic_preprocess picks: its candidate order, the closest aspect ratio, ties to the later one.
/// Upstream: `preprocess.zig:91  pub fn grid`.
#[must_use]
pub fn grid(width: usize, height: usize) -> [usize; 2] {
    let aspect = width as f64 / height as f64;
    let area = (width * height) as f64;
    let mut best = [1usize, 1];
    let mut best_diff = f64::INFINITY;
    for r in CANDIDATES {
        let diff = (aspect - r[0] as f64 / r[1] as f64).abs();
        if diff < best_diff {
            best_diff = diff;
            best = r;
        } else if diff == best_diff
            && area > 0.5 * (cfg::TILE_SIZE * cfg::TILE_SIZE * r[0] * r[1]) as f64
        {
            best = r;
        }
    }
    best
}

/// Every (i, j) with 2 <= i*j <= 16 in CPython's set iteration order, stably sorted by i*j.
/// Upstream: `preprocess.zig:107  const candidates`.
const CANDIDATES: [[usize; 2]; 49] = [
    [1, 2], [2, 1], [3, 1], [1, 3], [2, 2], [4, 1], [1, 4], [5, 1], [1, 5], [1, 6],
    [6, 1], [3, 2], [2, 3], [7, 1], [1, 7], [4, 2], [2, 4], [1, 8], [8, 1], [1, 9],
    [3, 3], [9, 1], [2, 5], [5, 2], [10, 1], [1, 10], [11, 1], [1, 11], [12, 1], [3, 4],
    [4, 3], [1, 12], [6, 2], [2, 6], [13, 1], [1, 13], [14, 1], [2, 7], [1, 14], [7, 2],
    [1, 15], [5, 3], [15, 1], [3, 5], [1, 16], [2, 8], [16, 1], [8, 2], [4, 4],
];

/// A page's views from its RGB rows; `tiles` is gundam mode.
/// Upstream: `preprocess.zig:116  pub fn views`.
///
/// # Errors
/// [`Error::EmptyPage`] when either dimension is zero.
pub fn views(rgb: &[u8], width: usize, height: usize, tiles: bool) -> Result<Views, Error> {
    if width == 0 || height == 0 {
        return Err(Error::EmptyPage);
    }
    if rgb.len() < width * height * 3 {
        return Err(Error::ShortPixels);
    }
    let src = View::of(rgb, width, height);
    let b = cfg::BASE_SIZE;
    // ImageOps.contain then pad: the long side to 1024, the short one rounded, centred on gray
    let mut rw = b;
    let mut rh = b;
    if width > height {
        rh = round_even(height as f64 / width as f64 * b as f64);
    }
    if width < height {
        rw = round_even(width as f64 / height as f64 * b as f64);
    }
    let mut canvas = vec![PAD_GRAY; b * b * 3];
    if rw > 0 && rh > 0 {
        let fitted = resize(Kind::Pillow, src, rw, rh);
        let x0 = round_even((b - rw) as f64 * 0.5);
        let y0 = round_even((b - rh) as f64 * 0.5);
        for y in 0..rh {
            let dst = ((y0 + y) * b + x0) * 3;
            let src_at = y * rw * 3;
            canvas[dst..dst + rw * 3].copy_from_slice(&fitted[src_at..src_at + rw * 3]);
        }
    }
    let mut global = vec![0u16; 3 * b * b];
    normalize(&canvas, b, &mut global);
    let t = cfg::TILE_SIZE;
    if !tiles || (width <= t && height <= t) {
        return Ok(Views {
            global,
            tiles: Vec::new(),
            across: 1,
            down: 1,
        });
    }
    let g = grid(width, height);
    let across = g[0];
    let down = g[1];
    let big = resize(Kind::Pillow, src, t * across, t * down);
    let mut out_tiles = vec![0u16; across * down * 3 * t * t];
    let mut crop = vec![0u8; t * t * 3];
    for ti in 0..across * down {
        let x0 = (ti % across) * t;
        let y0 = (ti / across) * t;
        for y in 0..t {
            let src_at = ((y0 + y) * t * across + x0) * 3;
            let dst = y * t * 3;
            crop[dst..dst + t * 3].copy_from_slice(&big[src_at..src_at + t * 3]);
        }
        normalize(&crop, t, &mut out_tiles[ti * 3 * t * t..ti * 3 * t * t + 3 * t * t]);
    }
    Ok(Views {
        global,
        tiles: out_tiles,
        across,
        down,
    })
}

/// View refusal. Upstream: `preprocess.zig:117  error.EmptyPage` (`ShortPixels`
/// is port-added for the Rust slice bounds check).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    EmptyPage,
    ShortPixels,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::EmptyPage => "EmptyPage",
            Error::ShortPixels => "ShortPixels",
        })
    }
}
impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `preprocess.zig:157`.
    #[test]
    fn pythons_rounding_the_tile_grids_the_publishers_code_picks_and_the_pages_token_counts() {
        assert_eq!(2, round_even(2.5));
        assert_eq!(4, round_even(3.5));
        assert_eq!(724, round_even(724.0775));
        assert_eq!([2, 3], grid(1240, 1754));
        assert_eq!([4, 3], grid(1754, 1240));
        assert_eq!([4, 4], grid(2000, 2000));
        assert_eq!([16, 1], grid(10000, 300));
        assert_eq!([2, 2], grid(700, 650));
        let v = Views {
            global: Vec::new(),
            tiles: Vec::new(),
            across: 2,
            down: 2,
        };
        assert_eq!(693, v.tokens());
        let b = Views {
            global: Vec::new(),
            tiles: Vec::new(),
            across: 1,
            down: 1,
        };
        assert_eq!(273, b.tokens());
    }
}
