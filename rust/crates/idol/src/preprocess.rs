//! idol-sdk's preprocess_image on the host, byte for byte as Pillow 13's
//! LANCZOS and torch's CPU compute it.
//!
//! Port of `zig/src/families/idol/preprocess.zig` (334 lines). Allocator
//! arguments become owning values. `decode` reaches PNG through
//! `tensorfold-core`'s PNG decoder; JPEG and WebP have no codec in this port
//! and refuse with the core codec's named errors (gap: upstream decodes both).

use tensorfold_core::picture::{self, Error as PictureError};
use tensorfold_core::picture_png;
use tensorfold_core::picture_resample::{Filter, Kind, View};

/// The picture's side.
///
/// Upstream: `preprocess.zig:6  pub const size`.
pub const SIZE: usize = 1024;
/// The crop's largest side: 16,384 (1 GiB of RGBA); a margin past it is
/// refused, not allocated.
///
/// Upstream: `preprocess.zig:195  pub const max_crop_side`.
pub const MAX_CROP_SIDE: usize = 16384;
/// The words for a photo this path refuses, where Pillow's mode would take
/// another path through the SDK.
///
/// Upstream: `preprocess.zig:30  pub const unsupported`.
pub const UNSUPPORTED: &str = "only 8-bit RGB, RGBA or grayscale PNGs, RGB or grayscale JPEGs and WebPs are supported";

/// CROP_MARGIN by mode: renders and generated images ('synthetic'), photos
/// ('real').
///
/// Upstream: `preprocess.zig:8  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Synthetic,
    Real,
}

/// Upstream: `preprocess.zig:9  pub fn margin`.
#[must_use]
pub fn margin(m: Mode) -> f64 {
    match m {
        Mode::Synthetic => 1.2,
        Mode::Real => 1.7,
    }
}

/// 8-bit pixels: 3 (Pillow's RGB, or L read as RGB) or 4 (RGBA) channels a
/// pixel.
///
/// Upstream: `preprocess.zig:17  pub const Image`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub pixels: Vec<u8>,
}

/// The preprocess path's refusals.
///
/// Upstream's error set plus the core picture decoder's error.
#[derive(Debug)]
pub enum Error {
    UnsupportedPhoto,
    BadCropMargin,
    NoObject,
    CropTooLarge,
    Decode(PictureError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedPhoto => f.write_str("UnsupportedPhoto"),
            Error::BadCropMargin => f.write_str("BadCropMargin"),
            Error::NoObject => f.write_str("NoObject"),
            Error::CropTooLarge => f.write_str("CropTooLarge"),
            Error::Decode(e) => write!(f, "Decode: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<PictureError> for Error {
    fn from(e: PictureError) -> Self {
        Error::Decode(e)
    }
}

/// PNG, JPEG or WebP bytes as Image.open gives them: no EXIF transpose, RGBA
/// only where Pillow's mode is RGBA.
///
/// Upstream: `preprocess.zig:33  pub fn decode`.
///
/// # Errors
/// [`Error::UnsupportedPhoto`] for another format or PNG mode, and
/// [`Error::Decode`] for the PNG decoder's or the missing JPEG/WebP codec's
/// refusal.
pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    let format = picture::sniff(bytes);
    let mut rgba = false;
    match format {
        picture::Format::Png => {
            // IHDR: depth at 24, colour type at 25; Pillow's P, LA, I;16 and
            // 1-bit modes take other paths
            if bytes.len() < 33 || bytes[24] != 8 {
                return Err(Error::UnsupportedPhoto);
            }
            match bytes[25] {
                0 | 2 => {}
                6 => rgba = true,
                _ => return Err(Error::UnsupportedPhoto),
            }
        }
        picture::Format::Webp => rgba = webp_alpha(bytes),
        picture::Format::Jpeg => {}
        picture::Format::Unknown => return Err(Error::UnsupportedPhoto),
    }
    let s = match format {
        picture::Format::Png => picture_png::decode(bytes)?,
        picture::Format::Jpeg => {
            // Gap: the port has no JPEG codec; upstream calls picture.jpeg.decode.
            return Err(Error::Decode(PictureError::NoJpegLibrary));
        }
        picture::Format::Webp => {
            // Gap: the port has no WebP codec; upstream calls picture.webp.decode.
            return Err(Error::Decode(PictureError::NoWebpLibrary));
        }
        picture::Format::Unknown => unreachable!(),
    };
    let ch: usize = if rgba { 4 } else { 3 };
    if s.channels == ch {
        return Ok(Image {
            width: s.width,
            height: s.height,
            channels: ch,
            pixels: s.data,
        });
    }
    // The core PNG decoder widens every PNG to RGBA; take the wanted channels.
    let mut out = Vec::with_capacity(s.width * s.height * ch);
    for px in s.data.chunks_exact(s.channels) {
        out.extend_from_slice(&px[..ch]);
    }
    Ok(Image {
        width: s.width,
        height: s.height,
        channels: ch,
        pixels: out,
    })
}

/// Whether Pillow opens a WebP as RGBA: VP8X's alpha flag, or a lossless
/// image's alpha bit.
///
/// Upstream: `preprocess.zig:65  fn webpAlpha`. Public here so the pure
/// header check is reachable without a WebP decoder.
#[must_use]
pub fn webp_alpha(b: &[u8]) -> bool {
    if b.len() < 30 {
        return false;
    }
    if &b[12..16] == b"VP8X" {
        return b[20] & 0x10 != 0;
    }
    if &b[12..16] == b"VP8L" {
        return (u32::from_le_bytes([b[21], b[22], b[23], b[24]]) >> 28) & 1 != 0;
    }
    false
}

/// Image.resize(LANCZOS) of 8-bit pixels (3 or 4 channels) through
/// core/picture's shared Lanczos-3.
///
/// Upstream: `preprocess.zig:73  pub fn resample`.
#[must_use]
pub fn resample(src: &[u8], w: usize, h: usize, ch: usize, ow: usize, oh: usize) -> Vec<u8> {
    tensorfold_core::picture_resample::resize_with(
        Kind::Pillow,
        Filter::Lanczos,
        View::of_channels(src, w, h, ch),
        ow,
        oh,
    )
}

/// v * b / 255, rounded to nearest.
///
/// Upstream: `preprocess.zig:78  fn premultiply`.
fn premultiply(v: u32, b: u32) -> u8 {
    let t = v * b + 128;
    ((t + (t >> 8)) >> 8) as u8
}

/// Image.resize of `im` as Pillow gives it: RGBA premultiplied by its alpha,
/// resized, then 255 v / a truncated.
///
/// Upstream: `preprocess.zig:84  pub fn resize`.
#[must_use]
pub fn resize(im: &Image, ow: usize, oh: usize) -> Image {
    if im.width == ow && im.height == oh {
        return Image {
            width: ow,
            height: oh,
            channels: im.channels,
            pixels: im.pixels.clone(),
        };
    }
    if im.channels == 3 {
        return Image {
            width: ow,
            height: oh,
            channels: 3,
            pixels: resample(&im.pixels, im.width, im.height, 3, ow, oh),
        };
    }
    let mut pre = im.pixels.clone();
    for px in pre.chunks_exact_mut(4) {
        let al = u32::from(px[3]);
        for c in &mut px[..3] {
            *c = premultiply(u32::from(*c), al);
        }
    }
    let mut out = resample(&pre, im.width, im.height, 4, ow, oh);
    for px in out.chunks_exact_mut(4) {
        let al = u32::from(px[3]);
        if al == 0 || al == 255 {
            continue;
        }
        for c in &mut px[..3] {
            *c = ((255 * u32::from(*c)) / al).min(255) as u8;
        }
    }
    Image {
        width: ow,
        height: oh,
        channels: 4,
        pixels: out,
    }
}

/// The first step: the short side to 1,024, each side int(round(side * 1024
/// / short)) (Python's round: half to even).
///
/// Upstream: `preprocess.zig:104  pub fn resizedSize`.
#[must_use]
pub fn resized_size(w: usize, h: usize) -> [usize; 2] {
    let scale = SIZE as f64 / w.min(h) as f64;
    [
        1.max(round_even(w as f64 * scale)),
        1.max(round_even(h as f64 * scale)),
    ]
}

/// Upstream: `preprocess.zig:109  fn roundEven`.
fn round_even(v: f64) -> usize {
    let f = v.floor();
    let d = v - f;
    let r = if d > 0.5 {
        f + 1.0
    } else if d < 0.5 || f % 2.0 == 0.0 {
        f
    } else {
        f + 1.0
    };
    r as usize
}

/// has_real_alpha: Pillow's mode RGBA with some alpha under 255.
///
/// Upstream: `preprocess.zig:117  pub fn hasRealAlpha`.
#[must_use]
pub fn has_real_alpha(im: &Image) -> bool {
    if im.channels != 4 {
        return false;
    }
    im.pixels.chunks_exact(4).any(|px| px[3] < 255)
}

/// One axis of an align_corners resize: scale (in - 1) / (out - 1) in fp32
/// (0 for one output).
///
/// Upstream: `preprocess.zig:150  pub const Axis`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    pub scale: f32,
    pub in_dim: usize,
}

/// A bilinear tap pair along one axis.
///
/// Upstream: `preprocess.zig:153  pub const Tap`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tap {
    pub lo: usize,
    pub hi: usize,
    pub l0: f32,
    pub l1: f32,
}

impl Axis {
    /// Upstream: `preprocess.zig:154  pub fn at`.
    #[must_use]
    pub fn at(self, o: usize) -> Tap {
        let real = self.scale * o as f32;
        let lo = (real as usize).min(self.in_dim - 1);
        let l1 = (real - lo as f32).clamp(0.0, 1.0);
        Tap {
            lo,
            hi: (lo + 1).min(self.in_dim - 1),
            l0: 1.0 - l1,
            l1,
        }
    }
}

/// Upstream: `preprocess.zig:162  pub fn axis`.
#[must_use]
pub fn axis(in_dim: usize, out: usize) -> Axis {
    let scale: f32 = if out > 1 {
        (in_dim - 1) as f32 / (out - 1) as f32
    } else {
        0.0
    };
    Axis {
        scale,
        in_dim,
    }
}

/// torch's CPU bilinear of channel c, fma(t0, w0, t1 w1) along each axis:
/// its bytes on a photo resized both ways.
///
/// Upstream: `preprocess.zig:168  fn bilinear`.
fn bilinear(v: &[f32], w: usize, c: usize, y: Tap, x: Tap) -> f32 {
    let row0 = v[(y.lo * w + x.lo) * 3 + c].mul_add(x.l0, v[(y.lo * w + x.hi) * 3 + c] * x.l1);
    let row1 = v[(y.hi * w + x.lo) * 3 + c].mul_add(x.l0, v[(y.hi * w + x.hi) * 3 + c] * x.l1);
    row0.mul_add(y.l0, row1 * y.l1)
}

/// BiRefNet's input [1024 * 1024, 3]: x / 255, torch's CPU bilinear
/// (align_corners) to 1,024, (x - mean) / std.
///
/// Upstream: `preprocess.zig:124  pub fn input`.
#[must_use]
pub fn input(im: &Image) -> Vec<f32> {
    let w = im.width;
    let h = im.height;
    let mut v = vec![0.0f32; w * h * 3];
    for i in 0..w * h {
        for c in 0..3 {
            v[i * 3 + c] = f32::from(im.pixels[i * im.channels + c]) / 255.0;
        }
    }
    let mean = [0.485f32, 0.456, 0.406];
    let sd = [0.229f32, 0.224, 0.225];
    let ys = axis(h, SIZE);
    let xs = axis(w, SIZE);
    let mut out = vec![0.0f32; SIZE * SIZE * 3];
    for oy in 0..SIZE {
        let y = ys.at(oy);
        for ox in 0..SIZE {
            let x = xs.at(ox);
            for c in 0..3 {
                let t = bilinear(&v, w, c, y, x);
                out[(oy * SIZE + ox) * 3 + c] = (t - mean[c]) / sd[c];
            }
        }
    }
    out
}

/// remove_background's alpha [h, w]: sigmoid, bilinear (align_corners), clamp
/// * 255 truncated, in fp32 as on MPS.
///
/// Upstream: `preprocess.zig:175  pub fn alpha`.
#[must_use]
pub fn alpha(logits: &[f32], w: usize, h: usize) -> Vec<u8> {
    assert_eq!(logits.len(), SIZE * SIZE);
    let s: Vec<f32> = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
    let ys = axis(SIZE, h);
    let xs = axis(SIZE, w);
    let mut out = vec![0u8; w * h];
    for oy in 0..h {
        let y = ys.at(oy);
        for ox in 0..w {
            let x = xs.at(ox);
            let top = (1.0 - x.l1) * s[y.lo * SIZE + x.lo] + x.l1 * s[y.lo * SIZE + x.hi];
            let bottom =
                (1.0 - x.l1) * s[y.hi * SIZE + x.lo] + x.l1 * s[y.hi * SIZE + x.hi];
            let v = (1.0 - y.l1) * top + y.l1 * bottom;
            out[oy * w + ox] = (v.clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
    out
}

/// A crop margin finish can take: above 0 and at most max_crop_side, past
/// which even a 1-pixel box's crop is too large.
///
/// Upstream: `preprocess.zig:198  pub fn checkMargin`.
///
/// # Errors
/// [`Error::BadCropMargin`] when `m` is non-finite, not positive or over
/// [`MAX_CROP_SIDE`].
pub fn check_margin(m: f64) -> Result<f64, Error> {
    if !(m > 0.0 && m <= MAX_CROP_SIDE as f64) {
        return Err(Error::BadCropMargin);
    }
    Ok(m)
}

/// The steps after the alpha: erode, crop, resize and paste on black, into
/// the 1024 x 1024 RGB the encoders see.
///
/// Upstream: `preprocess.zig:204  pub fn finish`.
///
/// # Errors
/// [`Error::BadCropMargin`], [`Error::CropTooLarge`], or [`Error::NoObject`]
/// when the alpha leaves nothing after the 3 x 3 erosion.
pub fn finish(
    im: &Image,
    given: Option<&[u8]>,
    crop_margin: f64,
    out: &mut [u8],
) -> Result<(), Error> {
    assert_eq!(out.len(), SIZE * SIZE * 3);
    check_margin(crop_margin)?;
    let w = im.width;
    let h = im.height;
    let al: Vec<u8> = match given {
        Some(g) => g.to_vec(),
        None => im.pixels.chunks_exact(4).map(|px| px[3]).collect(),
    };
    // ImageFilter.MinFilter(3): the minimum over the 3 x 3 neighbours inside
    // the picture
    let mut er = vec![0u8; w * h];
    let mut left: usize = w;
    let mut top: usize = h;
    let mut right: usize = 0;
    let mut bottom: usize = 0;
    for y in 0..h {
        for x in 0..w {
            let mut m: u8 = 255;
            for yy in y.saturating_sub(1)..(y + 2).min(h) {
                for xx in x.saturating_sub(1)..(x + 2).min(w) {
                    m = m.min(al[yy * w + xx]);
                }
            }
            er[y * w + x] = m;
            if m != 0 {
                left = left.min(x);
                right = right.max(x);
                top = top.min(y);
                bottom = bottom.max(y);
            }
        }
    }
    if left > right {
        return Err(Error::NoObject);
    }
    let cx = (left + right) as f64 / 2.0;
    let cy = (top + bottom) as f64 / 2.0;
    let half = (right - left).max(bottom - top) as f64 / 2.0 * crop_margin;
    // the box's sides are at most 2 half + 1: bound them before any integer
    // conversion
    if 2.0 * half + 1.0 > MAX_CROP_SIDE as f64 {
        return Err(Error::CropTooLarge);
    }
    // Python's int() truncates toward zero; Pillow's crop fills outside the
    // picture with zeros
    let bx = [cx - half, cy - half, cx + half, cy + half].map(|v| v as i64);
    if bx[2] <= bx[0] || bx[3] <= bx[1] {
        return Err(Error::NoObject);
    }
    let cw = (bx[2] - bx[0]) as usize;
    let ch = (bx[3] - bx[1]) as usize;
    let mut crop = vec![0u8; cw * ch * 4];
    for y in 0..ch {
        let sy = bx[1] + y as i64;
        if sy < 0 || sy >= h as i64 {
            continue;
        }
        for x in 0..cw {
            let sx = bx[0] + x as i64;
            if sx < 0 || sx >= w as i64 {
                continue;
            }
            let s = (sy * w as i64 + sx) as usize;
            let d = &mut crop[(y * cw + x) * 4..][..4];
            d[..3].copy_from_slice(&im.pixels[s * im.channels..][..3]);
            d[3] = er[s];
        }
    }
    let crop_im = Image {
        width: cw,
        height: ch,
        channels: 4,
        pixels: crop,
    };
    let big = resize(&crop_im, SIZE, SIZE);
    // paste on black with the alpha as the mask: v * a / 255, rounded
    for i in 0..SIZE * SIZE {
        let px = &big.pixels[i * 4..][..4];
        for c in 0..3 {
            out[i * 3 + c] = premultiply(u32::from(px[c]), u32::from(px[3]));
        }
    }
    Ok(())
}

/// preprocess's first step on a decoded photo: its short side to 1,024.
///
/// Upstream: `preprocess.zig:268  pub fn resizeFirst`.
#[must_use]
pub fn resize_first(im: &Image) -> Image {
    let s = resized_size(im.width, im.height);
    resize(im, s[0], s[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors preprocess.zig:273: Python's round halves to even, as
    /// preprocess's int(round(...)) sizes do.
    #[test]
    fn pythons_round_halves_to_even_as_preprocesses_int_round_sizes_do() {
        assert_eq!(2, round_even(2.5));
        assert_eq!(4, round_even(3.5));
        assert_eq!(1365, resized_size(1280, 960)[0]);
        assert_eq!(1024, resized_size(1280, 960)[1]);
    }

    /// Mirrors preprocess.zig:280: the shared LANCZOS keeps a flat picture
    /// flat, and the premultiply round-trips opaque pixels.
    #[test]
    fn the_shared_lanczos_keeps_a_flat_picture_flat_and_premultiply_round_trips_opaque_pixels() {
        let src = vec![200u8; 37 * 53 * 3];
        let out = resample(&src, 37, 53, 3, 100, 64);
        for v in out {
            assert_eq!(200, v);
        }
        for v in 0..256u32 {
            assert_eq!(v as u8, premultiply(v, 255));
        }
    }

    /// Mirrors preprocess.zig:291: an RGBA photo's resize gives Pillow 13's
    /// Image.resize(LANCZOS) bytes, shrinking and enlarging.
    #[test]
    fn an_rgba_photos_resize_gives_pillow_13s_image_resize_lanczos_bytes_shrinking_and_enlarging() {
        // Pillow 13.0.0: Image.fromarray(px, "RGBA").resize((w, h), Image.LANCZOS)
        // of the 9 x 7 picture below; FNV-1a
        let mut px = [0u8; 9 * 7 * 4];
        for (i, p) in px.iter_mut().enumerate() {
            *p = ((i * 37 + 11) % 256) as u8;
        }
        let alphas = [0u8, 255, 128, 37, 255, 200, 255, 9, 255];
        for i in 0..9 * 7 {
            px[i * 4 + 3] = alphas[i % 9];
        }
        let im = Image {
            width: 9,
            height: 7,
            channels: 4,
            pixels: px.to_vec(),
        };
        for (wh, want) in [
            ([5usize, 4], 0xbc5b_2fb2_57d8_02c2u64),
            ([12, 9], 0xd155_9dc6_5d4f_5715),
        ] {
            let out = resize(&im, wh[0], wh[1]);
            let mut f: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in &out.pixels {
                f = (f ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            assert_eq!(want, f);
        }
    }

    fn object_picture(w: usize, h: usize) -> Image {
        let mut px = vec![0u8; w * h * 4];
        // an opaque 6 x 4 block of colour at (5, 3)
        for y in 3..7 {
            for x in 5..11 {
                px[(y * w + x) * 4..][..4].copy_from_slice(&[200, 120, 40, 255]);
            }
        }
        Image {
            width: w,
            height: h,
            channels: 4,
            pixels: px,
        }
    }

    /// Mirrors preprocess.zig:317: a crop margin that is not finite or
    /// overflows the crop is refused, and one past the picture pads with
    /// black.
    #[test]
    fn a_crop_margin_that_is_not_finite_or_overflows_the_crop_is_refused_and_one_past_the_picture_pads_with_black()
    {
        let im = object_picture(16, 12);
        let mut out = vec![0u8; SIZE * SIZE * 3];
        for m in [
            1e300,
            16384.5,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            0.0,
            -1.0,
        ] {
            assert!(matches!(
                finish(&im, None, m, &mut out),
                Err(Error::BadCropMargin)
            ));
        }
        // the box's side past 16,384 (the object is 6 wide, eroded to 4):
        // refused before allocating
        assert!(matches!(
            finish(&im, None, 6000.0, &mut out),
            Err(Error::CropTooLarge)
        ));
        // a crop past the picture's edges (margin 6: 24 x 24 around a 16 x 12
        // picture) fills the outside with black
        finish(&im, None, 6.0, &mut out).expect("margin 6");
        assert_eq!(0, out[0]);
        let lit = out.iter().filter(|&&v| v != 0).count();
        assert!(lit > 0);
    }
}
