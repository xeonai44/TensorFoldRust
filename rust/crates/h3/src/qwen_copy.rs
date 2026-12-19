//! MiniMax-H3-Image's Qwen copy of a reference: its size, the processor's
//! size for it, and its LANCZOS pixels.
//!
//! Port of `zig/src/families/h3/qwen_copy.zig` (48 lines).

use tensorfold_core::picture::Rgb;
use tensorfold_core::picture_patches;
use tensorfold_core::picture_resample::{self, Filter, Kind, View};

/// The Qwen copy's short edge (qwen_copy.zig:6).
pub const QWEN_EDGE: usize = 1024;
/// Patch 16 times merge 2: the processor's side unit, and one vision token per
/// 2 x 2 patches (qwen_copy.zig:8).
pub const QWEN_FACTOR: usize = 32;
pub const MERGE: usize = 2;

/// A copy's width and height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub width: usize,
    pub height: usize,
}

/// The copy's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    H3ReferenceTooSmall,
    H3ReferenceAspect,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::H3ReferenceTooSmall => "H3ReferenceTooSmall",
            Error::H3ReferenceAspect => "H3ReferenceAspect",
        })
    }
}

impl std::error::Error for Error {}

/// `x` rounded to the nearest integer, ties to even, as Python's round() does
/// on a float64 (qwen_copy.zig:15).
fn round_even(x: f64) -> f64 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 {
        return f + 1.0;
    }
    if d < 0.5 {
        return f;
    }
    if f % 2.0 == 0.0 { f } else { f + 1.0 }
}

/// The Qwen copy's size: a 1,024 short edge kept, else both sides times
/// 1024 / short edge, snapped to 32 (half even) (qwen_copy.zig:21).
///
/// # Errors
/// [`Error::H3ReferenceTooSmall`] below one 32-pixel side.
pub fn qwen_bound(width: usize, height: usize) -> Result<Size, Error> {
    if width < QWEN_FACTOR || height < QWEN_FACTOR {
        return Err(Error::H3ReferenceTooSmall);
    }
    let short = width.min(height);
    if short == QWEN_EDGE {
        return Ok(Size { width, height });
    }
    let scale = QWEN_EDGE as f64 / short as f64;
    let snap = |v: f64| (1.0f64.max(round_even(v / QWEN_FACTOR as f64)) as usize) * QWEN_FACTOR;
    Ok(Size {
        width: snap(width as f64 * scale),
        height: snap(height as f64 * scale),
    })
}

/// The processor's size for a Qwen copy: smart resize to multiples of 32 in
/// its pixel bounds, a no-op when snapped (qwen_copy.zig:31).
///
/// # Errors
/// [`Error::H3ReferenceAspect`] for an aspect ratio or pixel bound refusal.
pub fn qwen_processed(s: Size, min_pixels: u64, max_pixels: u64) -> Result<Size, Error> {
    let r = picture_patches::smart_resize(
        s.height as u32,
        s.width as u32,
        QWEN_FACTOR as u32,
        min_pixels,
        max_pixels,
    )
    .map_err(|_| Error::H3ReferenceAspect)?;
    Ok(Size {
        width: r.w as usize,
        height: r.h as usize,
    })
}

/// The Qwen copy's RGB pixels: the original when its short edge is 1,024,
/// else Pillow's LANCZOS to [`qwen_bound`] (qwen_copy.zig:38).
///
/// # Errors
/// As [`qwen_bound`].
pub fn qwen_copy(rgb: &Rgb) -> Result<Rgb, Error> {
    let s = qwen_bound(rgb.width, rgb.height)?;
    if s.width == rgb.width && s.height == rgb.height {
        return Ok(Rgb {
            width: s.width,
            height: s.height,
            pixels: rgb.pixels.clone(),
        });
    }
    let view = View::of(&rgb.pixels, rgb.width, rgb.height);
    Ok(Rgb {
        width: s.width,
        height: s.height,
        pixels: picture_resample::resize_with(
            Kind::Pillow,
            Filter::Lanczos,
            view,
            s.width,
            s.height,
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A copy's sides snap to 32 with ties to even, a 1,024 short edge is
    /// kept, and a tiny reference refuses (qwen_copy.zig:21).
    #[test]
    fn the_qwen_copy_snaps_to_32_and_keeps_a_1024_short_edge() {
        assert_eq!(
            qwen_bound(1024, 512).unwrap(),
            Size {
                width: 2048,
                height: 1024
            }
        );
        assert_eq!(
            qwen_bound(1024, 1024).unwrap(),
            Size {
                width: 1024,
                height: 1024
            }
        );
        // 97 * 16 / 32 = 48.5 ties to the even 48
        assert_eq!(
            qwen_bound(64, 97).unwrap(),
            Size {
                width: 1024,
                height: 1536
            }
        );
        assert_eq!(qwen_bound(31, 64), Err(Error::H3ReferenceTooSmall));
        assert_eq!(
            qwen_processed(
                Size {
                    width: 1024,
                    height: 1024
                },
                4096,
                1 << 22
            )
            .unwrap(),
            Size {
                width: 1024,
                height: 1024
            }
        );
    }

    /// A 1,024-short-edge copy keeps its pixels, and a smaller one resamples
    /// to the snapped size (qwen_copy.zig:38).
    #[test]
    fn a_1024_short_edge_copy_keeps_its_pixels() {
        let rgb = Rgb {
            width: 1024,
            height: 1024,
            pixels: vec![7u8; 1024 * 1024 * 3],
        };
        let copy = qwen_copy(&rgb).unwrap();
        assert_eq!((copy.width, copy.height), (1024, 1024));
        assert_eq!(copy.pixels, rgb.pixels);
        let small = Rgb {
            width: 32,
            height: 32,
            pixels: vec![9u8; 32 * 32 * 3],
        };
        let copy = qwen_copy(&small).unwrap();
        assert_eq!((copy.width, copy.height), (1024, 1024));
        assert_eq!(copy.pixels.len(), 1024 * 1024 * 3);
    }
}
