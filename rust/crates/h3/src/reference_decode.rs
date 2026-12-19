//! H3-Image's reference loaders: upright RGB with alpha dropped, shared by
//! its vision and latent tools.
//!
//! Port of `zig/src/families/h3/reference_decode.zig` (46 lines).

use tensorfold_core::picture::{self, Limits, Rgb, Samples};
use tensorfold_core::picture_codec::{Codec, Refuse};
use tensorfold_core::picture_png;

/// The pixel bounds of a reference (reference_decode.zig:6).
const LIMITS: Limits = Limits {
    side: 1 << 15,
    pixels: 1 << 26,
};

/// The reference loader's refusals: its own and the picture's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NotPng,
    Invalid,
    Picture(picture::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NotPng => f.write_str("NotPng"),
            Error::Invalid => f.write_str("Invalid"),
            Error::Picture(e) => write!(f, "picture: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<picture::Error> for Error {
    fn from(e: picture::Error) -> Self {
        Error::Picture(e)
    }
}

/// The edit encoder's PNG, whose documented Pillow `convert("RGB")` drops
/// alpha (reference_decode.zig:11).
///
/// # Errors
/// [`Error::NotPng`] for another format, or the decoder's refusal.
pub fn encoder_png(bytes: &[u8]) -> Result<Rgb, Error> {
    if picture::sniff(bytes) != picture::Format::Png {
        return Err(Error::NotPng);
    }
    finish(picture_png::decode_with_limits(bytes, LIMITS)?)
}

/// The vision tool's PNG, JPEG or WebP, with the same alpha-drop semantics
/// (reference_decode.zig:17).
///
/// # Errors
/// [`Error::Invalid`] for an unknown format, or the decoder's refusal (the
/// JPEG and WebP codecs refuse by name without a library).
pub fn vision(bytes: &[u8]) -> Result<Rgb, Error> {
    let mut codec = Refuse;
    let s = match picture::sniff(bytes) {
        picture::Format::Png => picture_png::decode_with_limits(bytes, LIMITS)?,
        picture::Format::Jpeg => codec.jpeg(bytes, LIMITS)?,
        picture::Format::Webp => codec.webp(bytes, LIMITS)?,
        picture::Format::Unknown => return Err(Error::Invalid),
    };
    finish(s)
}

/// The samples with any alpha made opaque, then the picture's RGB finish
/// (reference_decode.zig:28).
fn finish(mut s: Samples) -> Result<Rgb, Error> {
    if s.channels == 4 {
        for i in (3..s.data.len()).step_by(4) {
            s.data[i] = 255;
        }
    }
    Ok(picture::finish(s))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 2 x 1 transparent RGBA PNG of the walk, base64-decoded.
    const PNG: [u8; 74] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0xf4,
        0x22, 0x7f, 0x8a, 0x00, 0x00, 0x00, 0x11, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xe0,
        0x51, 0xb2, 0x60, 0x38, 0x91, 0x62, 0xd4, 0x00, 0x00, 0x07, 0xd7, 0x02, 0x45, 0xe4, 0x01,
        0x77, 0xca, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];

    /// Upstream: `reference_decode.zig:37  test "h3 image tools decode the
    /// same transparent PNG RGB"`.
    #[test]
    fn h3_image_tools_decode_the_same_transparent_png_rgb() {
        let from_vision = vision(&PNG).unwrap();
        let from_encoder = encoder_png(&PNG).unwrap();
        assert_eq!(from_vision.width, from_encoder.width);
        assert_eq!(from_vision.height, from_encoder.height);
        assert_eq!(from_vision.pixels, [12, 34, 56, 200, 100, 50]);
        assert_eq!(from_vision.pixels, from_encoder.pixels);
    }
}
