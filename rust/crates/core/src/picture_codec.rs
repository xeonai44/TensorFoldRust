//! The platform seam for the picture codecs that need an optional library:
//! JPEG (libjpeg-turbo) and WebP (libwebp).
//!
//! Port of the codec-facing half of `zig/src/platform/sys.zig`'s `DynLib`
//! and the jpeg/webp rows of `zig/src/platform/optional_libraries.zig`,
//! redesigned safely: Zig loads the libraries at runtime with function
//! pointers, which Rust cannot do outside the two sanctioned `unsafe` places
//! (ADR-060). The seam keeps upstream's refusal semantics; a loader backend
//! can arrive later without changing the façade.

use crate::picture::{Error, Limits, Samples};

/// The libjpeg-turbo release Pillow 12.3 decoded with for TensorFold 0.6.6.
///
/// Upstream: `jpeg.zig:11  pub const pinned`.
pub const JPEG_PINNED: &str = "3.1.4.1";

/// The environment variable naming the libturbojpeg file to load.
///
/// Upstream: `jpeg.zig:14  pub const env`.
pub const JPEG_ENV: &str = "TENSORFOLD_LIBTURBOJPEG";

/// The libwebp release Pillow 13.0.0 bundles.
///
/// Upstream: `webp.zig:10  pub const pinned`.
pub const WEBP_PINNED: &str = "1.6.0";

/// The environment variable naming the libwebp decoder file to load.
///
/// Upstream: `webp.zig:14  pub const env`.
pub const WEBP_ENV: &str = "TENSORFOLD_LIBWEBP";

/// The JPEG library is not present.
///
/// Upstream: `optional_libraries.zig`'s jpeg row message
/// (`libturbojpeg.0.dylib is required for JPEG inputs (--vision); ...`).
#[cfg(target_os = "macos")]
pub const JPEG_MISSING: &str = "libturbojpeg.0.dylib is required for JPEG inputs (--vision); install libjpeg-turbo 3.1.4.1 and set TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path";
/// The JPEG library is not present.
#[cfg(target_os = "windows")]
pub const JPEG_MISSING: &str = "turbojpeg.dll is required for JPEG inputs (--vision); install libjpeg-turbo 3.1.4.1 and set TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path";
/// The JPEG library is not present.
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub const JPEG_MISSING: &str = "libturbojpeg.so.0 is required for JPEG inputs (--vision); install libjpeg-turbo 3.1.4.1 and set TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path";

/// The JPEG library is another release.
///
/// Upstream: `jpeg.zig:18  pub const wrong_version`.
#[cfg(target_os = "macos")]
pub const JPEG_WRONG_VERSION: &str = "JPEG images need libjpeg-turbo 3.1.4.1 (libturbojpeg); the library has another release, whose pixels can differ; libturbojpeg.0.dylib is required for JPEG inputs (--vision); install libjpeg-turbo 3.1.4.1 and set TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path";
/// The JPEG library is another release.
#[cfg(target_os = "windows")]
pub const JPEG_WRONG_VERSION: &str = "JPEG images need libjpeg-turbo 3.1.4.1 (libturbojpeg); the library has another release, whose pixels can differ; turbojpeg.dll is required for JPEG inputs (--vision); install libjpeg-turbo 3.1.4.1 and set TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path";
/// The JPEG library is another release.
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub const JPEG_WRONG_VERSION: &str = "JPEG images need libjpeg-turbo 3.1.4.1 (libturbojpeg); the library has another release, whose pixels can differ; libturbojpeg.so.0 is required for JPEG inputs (--vision); install libjpeg-turbo 3.1.4.1 and set TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path";

/// The WebP library is not present.
///
/// Upstream: `optional_libraries.zig`'s webp row message.
#[cfg(target_os = "macos")]
pub const WEBP_MISSING: &str = "libwebpdecoder.3.dylib is required for WebP inputs (--vision); install libwebp 1.6.0 and set TENSORFOLD_LIBWEBP to its decoder file, or put it on the documented loader path";
/// The WebP library is not present.
#[cfg(target_os = "windows")]
pub const WEBP_MISSING: &str = "libwebpdecoder.so.3 is required for WebP inputs (--vision); install libwebp 1.6.0 and set TENSORFOLD_LIBWEBP to its decoder file, or put it on the documented loader path";
/// The WebP library is not present.
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub const WEBP_MISSING: &str = "libwebpdecoder.so.3 is required for WebP inputs (--vision); install libwebp 1.6.0 and set TENSORFOLD_LIBWEBP to its decoder file, or put it on the documented loader path";

/// The WebP library is another release.
///
/// Upstream: `webp.zig:18  pub const wrong_version`.
#[cfg(target_os = "macos")]
pub const WEBP_WRONG_VERSION: &str = "WebP images need libwebp 1.6.0 (libwebpdecoder); the library has another release, whose pixels can differ; libwebpdecoder.3.dylib is required for WebP inputs (--vision); install libwebp 1.6.0 and set TENSORFOLD_LIBWEBP to its decoder file, or put it on the documented loader path";
/// The WebP library is another release.
#[cfg(target_os = "windows")]
pub const WEBP_WRONG_VERSION: &str = "WebP images need libwebp 1.6.0 (libwebpdecoder); the library has another release, whose pixels can differ; libwebpdecoder.so.3 is required for WebP inputs (--vision); install libwebp 1.6.0 and set TENSORFOLD_LIBWEBP to its decoder file, or put it on the documented loader path";
/// The WebP library is another release.
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub const WEBP_WRONG_VERSION: &str = "WebP images need libwebp 1.6.0 (libwebpdecoder); the library has another release, whose pixels can differ; libwebpdecoder.so.3 is required for WebP inputs (--vision); install libwebp 1.6.0 and set TENSORFOLD_LIBWEBP to its decoder file, or put it on the documented loader path";

/// A picture codec that may need a platform library.
///
/// Upstream: the `open`/`load`/`decodeWithLimits` surface of `jpeg.zig` and
/// `webp.zig` (its function-pointer tables), as one seam.
pub trait Codec {
    /// JPEG bytes as samples before orientation.
    ///
    /// # Errors
    /// The codec's refusal.
    fn jpeg(&mut self, bytes: &[u8], limits: Limits) -> Result<Samples, Error>;

    /// WebP bytes as samples before orientation.
    ///
    /// # Errors
    /// The codec's refusal.
    fn webp(&mut self, bytes: &[u8], limits: Limits) -> Result<Samples, Error>;
}

/// The no-library codec: upstream's named refusals when the pinned libraries
/// are absent.
///
/// Upstream parses the codec's header (and so its size limits) before it
/// loads the library; the seam refuses first, so an oversized JPEG reads as
/// [`Error::NoJpegLibrary`] until a loader parses it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Refuse;

impl Codec for Refuse {
    fn jpeg(&mut self, _bytes: &[u8], _limits: Limits) -> Result<Samples, Error> {
        Err(Error::NoJpegLibrary)
    }

    fn webp(&mut self, _bytes: &[u8], _limits: Limits) -> Result<Samples, Error> {
        Err(Error::NoWebpLibrary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::picture::{Format, Rgb, decode_with, sniff};

    /// A codec that records what it was asked and answers a fixed picture.
    #[derive(Default)]
    struct Fake {
        asked: Vec<Format>,
        generation: usize,
    }

    impl Codec for Fake {
        fn jpeg(&mut self, _bytes: &[u8], _limits: Limits) -> Result<Samples, Error> {
            self.asked.push(Format::Jpeg);
            self.generation += 1;
            Ok(Samples::new(1, 1, 3, vec![10, 20, 30]))
        }

        fn webp(&mut self, _bytes: &[u8], _limits: Limits) -> Result<Samples, Error> {
            self.asked.push(Format::Webp);
            self.generation += 1;
            Ok(Samples::new(1, 1, 3, vec![40, 50, 60]))
        }
    }

    /// The façade dispatches by signature through the seam, and the default
    /// seam refuses by name.
    #[test]
    fn the_seam_decides_by_signature_and_refuses_by_name() {
        let mut fake = Fake::default();
        let jpeg =
            decode_with(&[0xff, 0xd8, 0xff, 0], Limits::default(), &mut fake).expect("decoded");
        assert_eq!(
            jpeg,
            Rgb {
                width: 1,
                height: 1,
                pixels: vec![10, 20, 30]
            }
        );
        let webp = decode_with(b"RIFF\0\0\0\0WEBP", Limits::default(), &mut fake).expect("decoded");
        assert_eq!(webp.pixels, [40, 50, 60]);
        assert_eq!(fake.asked, [Format::Jpeg, Format::Webp]);
        assert_eq!(fake.generation, 2);

        assert_eq!(
            decode_with(&[0xff, 0xd8, 0xff, 0], Limits::default(), &mut Refuse),
            Err(Error::NoJpegLibrary)
        );
        assert_eq!(
            decode_with(b"RIFF\0\0\0\0WEBP", Limits::default(), &mut Refuse),
            Err(Error::NoWebpLibrary)
        );
        assert_eq!(sniff(&[0xff, 0xd8, 0xff]), Format::Jpeg);
        assert_eq!(crate::picture::problem(Error::NoJpegLibrary), JPEG_MISSING);
        assert_eq!(
            crate::picture::decoder_problem(Error::NoWebpLibrary),
            Some(WEBP_MISSING)
        );
        assert_eq!(crate::picture::decoder_problem(Error::Invalid), None);
    }
}
