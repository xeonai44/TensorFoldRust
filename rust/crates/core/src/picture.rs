//! Pictures as 0.6.6's images.py loaded them: PNG, JPEG or WebP bytes to
//! RGB, EXIF-oriented, alpha over white.
//!
//! Port of `zig/src/core/picture/picture.zig` (168 lines). PNG is decoded
//! here; JPEG and WebP need a platform library, which the port reaches
//! through the [`Codec`] seam instead of Zig's `DynLib` (ADR-060). The
//! default seam is [`Refuse`], upstream's named refusal when no library is
//! present.

use std::fmt;

pub use crate::picture_codec::{Codec, Refuse};

/// Why a picture was refused.
///
/// Upstream: `picture.zig:15  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The bytes are not a picture Pillow opens, or are damaged.
    Invalid,
    /// Past the caller's side or pixel limit.
    Oversized,
    /// An animated or multipage image.
    Animated,
    /// A CMYK JPEG, which 0.6.6 converted with Pillow's own formula.
    CmykJpeg,
    /// No libjpeg-turbo.
    NoJpegLibrary,
    /// A libjpeg-turbo of another release.
    JpegLibraryVersion,
    /// No libwebp.
    NoWebpLibrary,
    /// A libwebp of another release.
    WebpLibraryVersion,
    /// Out of memory.
    ///
    /// Rust aborts on allocation failure, so the port never constructs it;
    /// it stays for upstream's wording.
    OutOfMemory,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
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
        })
    }
}

impl std::error::Error for Error {}

/// 0.6.6's ImageLimits for one picture.
///
/// Upstream: `picture.zig:18  pub const max_side`.
pub const MAX_SIDE: u64 = 8192;

/// Upstream: `picture.zig:19  pub const max_pixels`.
pub const MAX_PIXELS: u64 = 16 << 20;

/// Pillow's MAX_IMAGE_PIXELS: its open warned past it, and 0.6.6 raised that
/// warning as invalid bytes.
///
/// Upstream: `picture.zig:22  const bomb_pixels`.
const BOMB_PIXELS: u64 = 89_478_485;

/// A header's size as 0.6.6 judged it: Pillow's open (no pixels, or past its
/// bomb bound: invalid), then its limits.
///
/// Upstream: `picture.zig:25  pub fn fits`.
///
/// # Errors
/// [`Error::Invalid`] for an empty or bomb-sized header, [`Error::Oversized`]
/// past the limits.
pub fn fits(width: u64, height: u64) -> Result<(), Error> {
    Limits::default().fits(width, height)
}

/// A caller's decoded-image budget, checked before a codec allocates pixel
/// storage.
///
/// Upstream: `picture.zig:30  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The longest side allowed.
    pub side: u64,
    /// The most pixels in all.
    pub pixels: u64,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            side: MAX_SIDE,
            pixels: MAX_PIXELS,
        }
    }
}

impl Limits {
    /// Upstream: `picture.zig:34  pub fn fits`.
    ///
    /// # Errors
    /// [`Error::Invalid`] for an empty or bomb-sized header,
    /// [`Error::Oversized`] past the limits.
    pub fn fits(self, width: u64, height: u64) -> Result<(), Error> {
        if self.side == 0 || self.pixels == 0 || width == 0 || height == 0 {
            return Err(Error::Invalid);
        }
        let count = width.checked_mul(height).ok_or(Error::Invalid)?;
        if count > BOMB_PIXELS {
            return Err(Error::Invalid);
        }
        if width.max(height) > self.side || count > self.pixels {
            return Err(Error::Oversized);
        }
        Ok(())
    }
}

/// Decoded samples before orientation: 3 (RGB) or 4 (RGBA) bytes a pixel, and
/// the orientation the tags give.
///
/// Upstream: `picture.zig:43  pub const Samples`. The port owns the data
/// where upstream returns an allocator's slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Samples {
    /// Columns as stored.
    pub width: usize,
    /// Rows as stored.
    pub height: usize,
    /// Bytes a pixel: 3 (RGB) or 4 (RGBA).
    pub channels: usize,
    /// The pixels, row by row.
    pub data: Vec<u8>,
    /// The EXIF orientation the tags give (1: as stored).
    pub orientation: u32,
}

impl Samples {
    /// Samples with no orientation tag.
    pub fn new(width: usize, height: usize, channels: usize, data: Vec<u8>) -> Samples {
        Samples {
            width,
            height,
            channels,
            data,
            orientation: 1,
        }
    }
}

/// Oriented RGB rows, three bytes a pixel.
///
/// Upstream: `picture.zig:52  pub const Rgb`. Its `deinit` is Rust's drop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb {
    /// Columns after orientation.
    pub width: usize,
    /// Rows after orientation.
    pub height: usize,
    /// Three bytes a pixel, alpha over white.
    pub pixels: Vec<u8>,
}

/// What the bytes are.
///
/// Upstream: `picture.zig:63  pub const Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// The eight-byte PNG signature.
    Png,
    /// JPEG's `FF D8 FF` start.
    Jpeg,
    /// A RIFF container whose form is WEBP.
    Webp,
    /// Anything else.
    Unknown,
}

/// The format Pillow would open the bytes as (0.6.6 opened PNG, JPEG and
/// WebP).
///
/// Upstream: `picture.zig:66  pub fn sniff`.
pub fn sniff(bytes: &[u8]) -> Format {
    if bytes.starts_with(crate::picture_png::SIGNATURE) {
        return Format::Png;
    }
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return Format::Jpeg;
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        return Format::Webp;
    }
    Format::Unknown
}

/// PNG, JPEG or WebP bytes as 0.6.6 loaded them: decoded,
/// ImageOps.exif_transpose, then any alpha pasted over white.
///
/// Upstream: `picture.zig:74  pub fn decode`. The port reaches JPEG and WebP
/// through [`Refuse`], the no-library behaviour.
///
/// # Errors
/// The decoder's refusal.
pub fn decode(bytes: &[u8]) -> Result<Rgb, Error> {
    decode_with_limits(bytes, Limits::default())
}

/// The same with a caller's budget.
///
/// Upstream: `picture.zig:78  pub fn decodeWithLimits`.
///
/// # Errors
/// The decoder's refusal.
pub fn decode_with_limits(bytes: &[u8], limits: Limits) -> Result<Rgb, Error> {
    decode_with(bytes, limits, &mut Refuse)
}

/// The same through a codec seam (the platform layer's JPEG and WebP).
///
/// # Errors
/// The decoder's refusal.
pub fn decode_with<C: Codec>(bytes: &[u8], limits: Limits, codec: &mut C) -> Result<Rgb, Error> {
    let s = match sniff(bytes) {
        Format::Png => crate::picture_png::decode_with_limits(bytes, limits)?,
        Format::Jpeg => codec.jpeg(bytes, limits)?,
        Format::Webp => codec.webp(bytes, limits)?,
        Format::Unknown => return Err(Error::Invalid),
    };
    Ok(finish(s))
}

/// 0.6.6's words for each refusal.
///
/// Upstream: `picture.zig:90  pub fn problem`.
pub fn problem(err: Error) -> &'static str {
    match err {
        Error::Oversized => "image dimensions exceed the decoded pixel limit",
        Error::Animated => "animated and multipage images are unsupported; send a single frame",
        Error::CmykJpeg => CMYK,
        Error::NoJpegLibrary => crate::picture_codec::JPEG_MISSING,
        Error::JpegLibraryVersion => crate::picture_codec::JPEG_WRONG_VERSION,
        Error::NoWebpLibrary => crate::picture_codec::WEBP_MISSING,
        Error::WebpLibraryVersion => crate::picture_codec::WEBP_WRONG_VERSION,
        Error::OutOfMemory => "out of memory decoding the image",
        Error::Invalid => "image bytes are invalid or unsupported; use JPEG, PNG or WebP",
    }
}

/// A CMYK JPEG: 0.6.6 converted it with Pillow's own CMYK formula; this
/// decoder refuses it by name.
///
/// Upstream: `picture.zig:105  const cmyk`.
const CMYK: &str = "CMYK JPEG images are unsupported here; send an RGB or grayscale JPEG, or a PNG";

/// The words for the refusals only the decoder knows (the libraries, CMYK),
/// for callers that word the rest themselves.
///
/// Upstream: `picture.zig:108  pub fn decoderProblem`.
pub fn decoder_problem(err: Error) -> Option<&'static str> {
    match err {
        Error::CmykJpeg => Some(CMYK),
        Error::NoJpegLibrary => Some(crate::picture_codec::JPEG_MISSING),
        Error::JpegLibraryVersion => Some(crate::picture_codec::JPEG_WRONG_VERSION),
        Error::NoWebpLibrary => Some(crate::picture_codec::WEBP_MISSING),
        Error::WebpLibraryVersion => Some(crate::picture_codec::WEBP_WRONG_VERSION),
        _ => None,
    }
}

/// The width and height of `s` once oriented: orientations 5-8 swap them.
///
/// Upstream: `picture.zig:120  pub fn orientedSize`.
pub fn oriented_size(s: &Samples) -> [usize; 2] {
    if (5..=8).contains(&s.orientation) {
        [s.height, s.width]
    } else {
        [s.width, s.height]
    }
}

/// The stored (column, row) the oriented pixel (x, y) reads; an orientation
/// outside 2-8 keeps the picture as stored.
///
/// Upstream: `picture.zig:125  pub fn orientedFrom`.
pub fn oriented_from(s: &Samples, x: usize, y: usize) -> [usize; 2] {
    match s.orientation {
        2 => [s.width - 1 - x, y],
        3 => [s.width - 1 - x, s.height - 1 - y],
        4 => [x, s.height - 1 - y],
        5 => [y, x],
        6 => [y, s.height - 1 - x],
        7 => [s.width - 1 - y, s.height - 1 - x],
        8 => [s.width - 1 - y, x],
        _ => [x, y],
    }
}

/// The transpose for an orientation (2-8; any other value keeps the picture
/// as stored), then alpha over white.
///
/// Upstream: `picture.zig:139  pub fn finish`.
pub fn finish(s: Samples) -> Rgb {
    let [w, h] = oriented_size(&s);
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let [sx, sy] = oriented_from(&s, x, y);
            let at = (sy * s.width + sx) * s.channels;
            let px = &s.data[at..][..s.channels];
            let alpha: u8 = if s.channels == 4 { px[3] } else { 255 };
            for (o, v) in out[(y * w + x) * 3..][..3].iter_mut().zip(&px[..3]) {
                *o = over_white(*v, alpha);
            }
        }
    }
    Rgb {
        width: w,
        height: h,
        pixels: out,
    }
}

/// `c` at `alpha` over white, rounded as an exact division by 255 (an opaque
/// pixel keeps its value).
///
/// Upstream: `picture.zig:152  pub fn overWhite`.
pub fn over_white(c: u8, alpha: u8) -> u8 {
    let t = 255u32 * (255 - alpha) as u32 + c as u32 * alpha as u32 + 128;
    ((t + (t >> 8)) >> 8) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `picture_test.zig:294  test "sizes are judged as 0.6.6
    /// judged them"`.
    #[test]
    fn sizes_are_judged_as_0_6_6_judged_them() {
        assert_eq!(fits(8192, 2048), Ok(()));
        assert_eq!(fits(8193, 1), Err(Error::Oversized));
        assert_eq!(fits(0, 5), Err(Error::Invalid)); // Pillow's open found no image
        assert_eq!(fits(4097, 4096), Err(Error::Oversized));
        assert_eq!(fits(9000, 10000), Err(Error::Invalid)); // Pillow's bomb bound first
        assert_eq!(fits(0, 100_000_000), Err(Error::Invalid));
    }

    /// Upstream: `picture_test.zig:303  test "explicit decode limits admit a
    /// large source while retaining defaults and the absolute bomb bound"`.
    #[test]
    fn explicit_limits_admit_a_large_source() {
        let larger = Limits {
            pixels: 32 << 20,
            ..Limits::default()
        };
        assert_eq!(fits(5184, 3456), Err(Error::Oversized));
        assert_eq!(larger.fits(5184, 3456), Ok(()));
        assert_eq!(larger.fits(8193, 1), Err(Error::Oversized));
        assert_eq!(larger.fits(8192, 4097), Err(Error::Oversized));
        assert_eq!(larger.fits(u64::MAX, 2), Err(Error::Invalid));
        assert_eq!(
            (Limits {
                side: 100000,
                pixels: 100000000
            })
            .fits(9000, 10000),
            Err(Error::Invalid)
        );
        assert_eq!(
            (Limits {
                pixels: 0,
                ..Limits::default()
            })
            .fits(1, 1),
            Err(Error::Invalid)
        );
    }

    /// Upstream: `picture_test.zig:333  test "alpha over white keeps opaque
    /// values and whitens clear ones"`.
    #[test]
    fn alpha_over_white_keeps_opaque_values() {
        for c in 0..=255u8 {
            assert_eq!(over_white(c, 255), c);
        }
        assert_eq!(over_white(0, 0), 255);
        assert_eq!(over_white(10, 128), 132);
    }

    /// Upstream: `picture_test.zig:339  test "orientations transpose as
    /// Pillow's do"`.
    #[test]
    fn orientations_transpose_as_pillows_do() {
        let mut px = [0u8; 18]; // 3 x 2, each pixel its index: 0 1 2 / 3 4 5
        for i in 0..6 {
            px[i * 3..][..3].fill(i as u8);
        }
        let want: [&[u8]; 7] = [
            &[2, 1, 0, 5, 4, 3],
            &[5, 4, 3, 2, 1, 0],
            &[3, 4, 5, 0, 1, 2],
            &[0, 3, 1, 4, 2, 5],
            &[3, 0, 4, 1, 5, 2],
            &[5, 2, 4, 1, 3, 0],
            &[2, 5, 1, 4, 0, 3],
        ];
        for (w, o) in want.iter().zip(2..) {
            let out = finish(Samples {
                width: 3,
                height: 2,
                channels: 3,
                data: px.to_vec(),
                orientation: o,
            });
            for (i, v) in w.iter().enumerate() {
                assert_eq!(*v, out.pixels[i * 3]);
            }
        }
    }

    /// The format the signature decides, and the unknown bytes.
    #[test]
    fn the_format_follows_the_signature() {
        assert_eq!(sniff(crate::picture_png::SIGNATURE), Format::Png);
        assert_eq!(sniff(&[0xff, 0xd8, 0xff, 0]), Format::Jpeg);
        assert_eq!(sniff(b"RIFF\0\0\0\0WEBP"), Format::Webp);
        assert_eq!(sniff(b"RIFF\0\0\0\0WAVE"), Format::Unknown);
        assert_eq!(sniff(b"GIF89a"), Format::Unknown);
    }
}
