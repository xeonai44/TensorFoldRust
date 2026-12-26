//! Inkling 2's image processor on the host: Inkling2ImageProcessor's
//! 40-pixel patches and the tower's input tables.
//!
//! Port of `zig/src/families/inkling2/image.zig` (247 lines). All pure host
//! code is ported. The upstream allocator arguments become owned `Vec`s and
//! `decode` goes through `tensorfold_core::picture`'s codec seam (the same
//! seam `core.picture` uses in Zig).

use tensorfold_core::picture::{self, Codec, Limits, Rgb, Samples};

use crate::bf16_round;

/// Pixels a decoder token covers: the native 20-pixel patch, 2 x 2 merged
/// (upstream `image.zig:8  pub const side`).
pub const SIDE: usize = 40;
pub const PATCH: usize = 20;
pub const MERGE: usize = 2;
/// The learned position table's side (upstream `image.zig:11`).
pub const GRID: usize = 32;
/// A native patch's inputs: row, column, channel (upstream `image.zig:12`).
pub const PATCH_WIDTH: usize = 3 * PATCH * PATCH;
/// Rotary pairs a 64-wide head: 16 by column, then 16 by row
/// (upstream `image.zig:13`).
pub const PAIRS: usize = 32;
const THETA: f32 = 10_000.0;
/// Pixels outside the picture, on the 0-255 scale (upstream `image.zig:15`).
const PAD: f32 = -1.0;
/// The fused mean and std (0.5 each, rescale 1/255) as fp32
/// (upstream `image.zig:16-17`).
const MEAN: f32 = 0.5 * 255.0;
const STD_: f32 = 0.5 * 255.0;

/// The release's placeholder: one per decoder image token, its rows replaced
/// by the tower's (upstream `image.zig:20  pub const image_token`).
pub const IMAGE_TOKEN: u32 = 200_054;
/// The chat template's marker ahead of an image's placeholders
/// (upstream `image.zig:22  pub const image_marker`).
pub const IMAGE_MARKER: &str = "<|content_image|>";

/// Why a picture was refused by [`prepare`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ImageTooLarge,
    Picture(picture::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::ImageTooLarge => f.write_str("ImageTooLarge"),
            Error::Picture(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<picture::Error> for Error {
    fn from(e: picture::Error) -> Self {
        Error::Picture(e)
    }
}

/// One picture: its normalized patches ([tokens][40][40][3] fp32, the
/// processor's pixel_values) and its grid
/// (upstream `image.zig:25  pub const Prepared`).
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub pixels: Vec<f32>,
    pub rows: u32,
    pub cols: u32,
}

impl Prepared {
    /// Decoder image tokens the picture covers (upstream `image.zig:30`).
    #[must_use]
    pub fn tokens(&self) -> u32 {
        self.rows * self.cols
    }
}

/// Decoder tokens a picture of `w` x `h` pixels takes: no resize, one per
/// 40-pixel cell of the padded grid (upstream `image.zig:41  pub fn tokensFor`).
#[must_use]
pub fn tokens_for(w: usize, h: usize) -> usize {
    h.div_ceil(SIDE) * w.div_ceil(SIDE)
}

/// The processor's composite: (c * alpha + bg * (255 - alpha) + 127) // 255
/// in integers (upstream `image.zig:65  pub fn over`).
#[must_use]
pub fn over(c: u8, alpha: u8, bg: u32) -> u8 {
    ((u32::from(c) * u32::from(alpha) + bg * (255 - u32::from(alpha)) + 127) / 255) as u8
}

/// `picture.finish`'s transpose of 4-channel samples into `out`
/// (upstream `image.zig:70  fn orient4`).
fn orient4(s: &Samples, out: &mut [u8]) -> (usize, usize) {
    let [w, h] = picture::oriented_size(s);
    for y in 0..h {
        for x in 0..w {
            let [sx, sy] = picture::oriented_from(s, x, y);
            let dst = (y * w + x) * 4;
            let src = (sy * s.width + sx) * 4;
            out[dst..dst + 4].copy_from_slice(&s.data[src..src + 4]);
        }
    }
    (w, h)
}

/// PNG, JPEG or WebP bytes as the processor reads them: EXIF-oriented, alpha
/// over its 8-pixel checkerboard (upstream `image.zig:49  pub fn decode`).
///
/// # Errors
/// The picture decoder's refusal.
pub fn decode(bytes: &[u8], limits: Limits) -> Result<Rgb, picture::Error> {
    decode_with(bytes, limits, &mut picture::Refuse)
}

/// [`decode`] through an explicit codec seam for JPEG and WebP.
///
/// # Errors
/// The picture decoder's refusal.
pub fn decode_with<C: Codec>(
    bytes: &[u8],
    limits: Limits,
    codec: &mut C,
) -> Result<Rgb, picture::Error> {
    let s = match picture::sniff(bytes) {
        picture::Format::Png => tensorfold_core::picture_png::decode_with_limits(bytes, limits)?,
        picture::Format::Jpeg => codec.jpeg(bytes, limits)?,
        picture::Format::Webp => codec.webp(bytes, limits)?,
        picture::Format::Unknown => return Err(picture::Error::Invalid),
    };
    if s.channels != 4 {
        return Ok(picture::finish(s));
    }
    // Orient the alpha with the colours, then composite over the processor's
    // checkerboard instead of white.
    let mut rgba = vec![0u8; s.width * s.height * 4];
    let (w, h) = orient4(&s, &mut rgba);
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let px = &rgba[(y * w + x) * 4..][..4];
            let bg: u32 = if (y / 8 + x / 8) % 2 == 0 { 204 } else { 153 };
            for (o, v) in out[(y * w + x) * 3..][..3].iter_mut().zip(px[..3].iter()) {
                *o = over(*v, px[3], bg);
            }
        }
    }
    Ok(Rgb {
        width: w,
        height: h,
        pixels: out,
    })
}

/// RGB rows to the processor's pixel_values: padded with -1 to the 40-pixel
/// grid, (v - 127.5) / 127.5 in fp32 (upstream `image.zig:88  pub fn patches`).
#[must_use]
pub fn patches(img: &Rgb) -> Prepared {
    let rows = (img.height.div_ceil(SIDE)) as u32;
    let cols = (img.width.div_ceil(SIDE)) as u32;
    let mut px = vec![0f32; rows as usize * cols as usize * SIDE * SIDE * 3];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            for y in 0..SIDE {
                let iy = r * SIDE + y;
                for x in 0..SIDE {
                    let ix = c * SIDE + x;
                    let at = (((r * cols as usize + c) * SIDE + y) * SIDE + x) * 3;
                    for ch in 0..3 {
                        let v: f32 = if iy < img.height && ix < img.width {
                            f32::from(img.pixels[(iy * img.width + ix) * 3 + ch])
                        } else {
                            PAD
                        };
                        px[at + ch] = (v - MEAN) / STD_;
                    }
                }
            }
        }
    }
    Prepared {
        pixels: px,
        rows,
        cols,
    }
}

/// Bytes to patches: decode, then patches; refuses pictures over `max_tokens`
/// (upstream `image.zig:107  pub fn prepare`).
///
/// # Errors
/// [`Error::ImageTooLarge`] past `max_tokens`, or the decoder's refusal.
pub fn prepare(bytes: &[u8], max_tokens: u32) -> Result<Prepared, Error> {
    prepare_with(bytes, max_tokens, &mut picture::Refuse)
}

/// [`prepare`] through an explicit codec seam.
///
/// # Errors
/// [`Error::ImageTooLarge`] past `max_tokens`, or the decoder's refusal.
pub fn prepare_with<C: Codec>(
    bytes: &[u8],
    max_tokens: u32,
    codec: &mut C,
) -> Result<Prepared, Error> {
    let img = decode_with(bytes, Limits::default(), codec)?;
    if tokens_for(img.width, img.height) as u64 > u64::from(max_tokens) {
        return Err(Error::ImageTooLarge);
    }
    Ok(patches(&img))
}

/// The words for a refusal of prepare's own (upstream `image.zig:118  pub fn explain`).
#[must_use]
pub fn explain(err: Error) -> Option<&'static str> {
    match err {
        Error::ImageTooLarge => {
            Some("image too large for the tower's limit (one token per 40 x 40 pixels, no resize)")
        }
        Error::Picture(picture::Error::Invalid) => Some(picture::problem(picture::Error::Invalid)),
        Error::Picture(picture::Error::Oversized) => {
            Some(picture::problem(picture::Error::Oversized))
        }
        Error::Picture(picture::Error::Animated) => Some(picture::problem(picture::Error::Animated)),
        Error::Picture(e) => picture::decoder_problem(e),
    }
}

/// Native patches a picture holds: 4 a token, in merge order (token raster,
/// then the 2 x 2 block raster) (upstream `image.zig:134  pub fn patchCount`).
#[must_use]
pub fn patch_count(p: &Prepared) -> usize {
    p.tokens() as usize * MERGE * MERGE
}

/// A merge-order patch's (row, column) on the native patch grid
/// (upstream `image.zig:139  pub fn place`).
#[must_use]
pub fn place(i: usize, cols: u32) -> [usize; 2] {
    let t = i / (MERGE * MERGE);
    let inside = i % (MERGE * MERGE);
    let cols = cols as usize;
    [
        t / cols * MERGE + inside / MERGE,
        t % cols * MERGE + inside % MERGE,
    ]
}

/// The patch embedding's input rows as bf16 bits: [patches][row][column][channel]
/// (the tower's reshape) (upstream `image.zig:145  pub fn patchRows`).
///
/// # Panics
/// Panics when `out` is shorter than `patch_count(p) * PATCH_WIDTH`.
pub fn patch_rows(p: &Prepared, out: &mut [u16]) {
    for i in 0..patch_count(p) {
        let t = i / (MERGE * MERGE);
        let my = i % (MERGE * MERGE) / MERGE;
        let mx = i % MERGE;
        for y in 0..PATCH {
            for x in 0..PATCH {
                for ch in 0..3 {
                    let v = p.pixels
                        [((t * SIDE + my * PATCH + y) * SIDE + mx * PATCH + x) * 3 + ch];
                    out[i * PATCH_WIDTH + (y * PATCH + x) * 3 + ch] = bf16_round::bits(v);
                }
            }
        }
    }
}

/// One axis's two bilinear taps and weights (torch's align_corners=False
/// interpolation, edge taps clamped) (upstream `image.zig:160  const Taps`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Taps {
    t: [u32; 2],
    w: [f32; 2],
}

/// Upstream `image.zig:162  fn axis`.
fn axis(index: usize, size: usize) -> Taps {
    let src = (index as f32 + 0.5) * GRID as f32 / size as f32 - 0.5;
    let fl = src.floor();
    let mut out = Taps {
        t: [0; 2],
        w: [0.0; 2],
    };
    for o in 0..2 {
        let raw = fl as i64 + o as i64;
        out.t[o] = raw.clamp(0, GRID as i64 - 1) as u32;
        out.w[o] = (1.0 - (src - fl - o as f32).abs()).max(0.0);
    }
    out
}

/// Each patch's four position-table rows and fp32 weights (h0 w0, h0 w1,
/// h1 w0, h1 w1), as the tower resamples
/// (upstream `image.zig:176  pub fn positionTaps`).
///
/// # Panics
/// Panics when `taps` or `weights` is shorter than `patch_count(p) * 4`.
pub fn position_taps(p: &Prepared, taps: &mut [u32], weights: &mut [f32]) {
    let h_size = p.rows as usize * MERGE;
    let w_size = p.cols as usize * MERGE;
    for i in 0..patch_count(p) {
        let rc = place(i, p.cols);
        let h = axis(rc[0], h_size);
        let w = axis(rc[1], w_size);
        for a in 0..2 {
            for b in 0..2 {
                let k = i * 4 + a * 2 + b;
                taps[k] = h.t[a] * GRID as u32 + w.t[b];
                weights[k] = h.w[a] * w.w[b];
            }
        }
    }
}

/// Rotary cos and sin a sequence row ([rows][32] fp32): row 0 the class token
/// at (0, 0), patch i at its place + 1
/// (upstream `image.zig:189  pub fn rotary`).
///
/// # Panics
/// Panics when `cs` or `sn` is shorter than `(patch_count(p) + 1) * PAIRS`.
pub fn rotary(p: &Prepared, cs: &mut [f32], sn: &mut [f32], on: bool) {
    let mut inv = [0f32; PAIRS / 2];
    for (i, f) in inv.iter_mut().enumerate() {
        *f = 1.0 / THETA.powf((2 * i) as f32 / PAIRS as f32);
    }
    for r in 0..patch_count(p) + 1 {
        let rc: [usize; 2] = if r == 0 {
            [0, 0]
        } else {
            let q = place(r - 1, p.cols);
            [q[0] + 1, q[1] + 1]
        };
        for j in 0..PAIRS {
            let pos = if j < PAIRS / 2 { rc[1] } else { rc[0] } as f32;
            let ang = pos * inv[j % (PAIRS / 2)];
            cs[r * PAIRS + j] = if on { ang.cos() } else { 1.0 };
            sn[r * PAIRS + j] = if on { ang.sin() } else { 0.0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `image.zig:192  test "tokens: one per 40-pixel cell, padded up"`.
    #[test]
    fn tokens_one_per_40_pixel_cell_padded_up() {
        assert_eq!(15, tokens_for(200, 120));
        assert_eq!(117, tokens_for(333, 517));
        assert_eq!(2, tokens_for(37, 45));
    }

    /// Mirrors `image.zig:198  test "checkerboard composite as the processor rounds it"`.
    #[test]
    fn checkerboard_composite_as_the_processor_rounds_it() {
        assert_eq!(10, over(10, 255, 204));
        assert_eq!(204, over(10, 0, 204));
        assert_eq!(
            ((100 * 128 + 153 * 127 + 127) / 255) as u8,
            over(100, 128, 153)
        );
    }

    /// Mirrors `image.zig:204  test "merge order and bilinear taps against torch's interpolation formula"`.
    #[test]
    fn merge_order_and_bilinear_taps_against_torchs_interpolation_formula() {
        assert_eq!([0, 1], place(1, 5));
        assert_eq!([1, 0], place(2, 5));
        assert_eq!([0, 2], place(4, 5));
        assert_eq!([2, 0], place(20, 5));
        let a0 = axis(0, 6);
        assert_eq!([2, 3], a0.t);
        assert!((a0.w[0] - 0.833_333_3f32).abs() < 1e-6);
        let e = axis(0, 64);
        assert_eq!([0, 0], e.t);
        assert_eq!([0.25, 0.75], e.w);
    }

    /// Mirrors `image.zig:218  test "patches: padding reads -1 on the 0-255 scale, the patch rows reorder by 20-pixel blocks"`.
    #[test]
    fn patches_padding_reads_minus_one_and_patch_rows_reorder_by_20_pixel_blocks() {
        let mut px = vec![0u8; 41 * 3];
        px[40 * 3] = 255;
        let p = patches(&Rgb {
            width: 41,
            height: 1,
            pixels: px,
        });
        assert_eq!(2, p.cols);
        assert_eq!(-1.0, p.pixels[0]);
        assert_eq!((-1.0 - 127.5) / 127.5, p.pixels[3 * SIDE]);
        assert_eq!(1.0, p.pixels[SIDE * SIDE * 3]);
        let mut rows = vec![0u16; patch_count(&p) * PATCH_WIDTH];
        patch_rows(&p, &mut rows);
        assert_eq!(bf16_round::bits(1.0), rows[4 * PATCH_WIDTH]);
    }

    /// Mirrors `image.zig:234  test "the alpha turns with the colours: orient4 places pixels as picture.finish does"`.
    #[test]
    fn the_alpha_turns_with_the_colours() {
        let mut px = vec![0u8; 3 * 2 * 4];
        for (i, v) in px.iter_mut().enumerate() {
            *v = if i % 4 == 3 { 255 } else { i as u8 };
        }
        for o in 0..10u32 {
            let s = Samples {
                width: 3,
                height: 2,
                channels: 4,
                data: px.clone(),
                orientation: o,
            };
            let want = picture::finish(s.clone());
            let mut got = vec![0u8; px.len()];
            let (w, h) = orient4(&s, &mut got);
            assert_eq!(want.width, w);
            assert_eq!(want.height, h);
            for i in 0..w * h {
                assert_eq!(&want.pixels[i * 3..][..3], &got[i * 4..][..3]);
            }
        }
    }
}
