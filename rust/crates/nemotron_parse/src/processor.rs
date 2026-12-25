//! Parse's aspect-preserving Pillow resize, NaViT white padding, and raw RGB
//! patch order.
//!
//! Port of `zig/src/families/nemotron_parse/processor.zig` (100 lines).

use tensorfold_core::picture::{self, Rgb};
use tensorfold_core::picture_resample::{self, Filter, Kind, View};
use tensorfold_core::wyhash::Wyhash;

use crate::config as c;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    Oversized,
    ImageTooSmall,
    BadPixels,
    ContextExceeded,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Invalid => "Invalid",
            Error::Oversized => "Oversized",
            Error::ImageTooSmall => "ImageTooSmall",
            Error::BadPixels => "BadPixels",
            Error::ContextExceeded => "ContextExceeded",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl From<picture::Error> for Error {
    fn from(e: picture::Error) -> Self {
        match e {
            picture::Error::Oversized => Error::Oversized,
            _ => Error::Invalid,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub h: usize,
    pub w: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub content: Size,
    pub padded: Size,
}

impl Geometry {
    #[must_use]
    pub fn patches(&self) -> usize {
        (self.padded.h / c::PATCH) * (self.padded.w / c::PATCH)
    }

    #[must_use]
    pub fn tokens(&self) -> usize {
        self.patches() / 4 + 1
    }

    /// Upstream: `processor.zig  pub fn fits`.
    pub fn fits(&self, text: usize, window: usize) -> Result<(), Error> {
        if window > c::CONTEXT as usize || self.tokens() > window || text > window - self.tokens() {
            return Err(Error::ContextExceeded);
        }
        Ok(())
    }
}

/// Follow the processor's two sequential float64 truncations, including small-image preservation.
///
/// Upstream: `processor.zig  pub fn geometry`.
pub fn geometry(height: usize, width: usize) -> Result<Geometry, Error> {
    if height == 0 || width == 0 {
        return Err(Error::Invalid);
    }
    if height as u64 > picture::MAX_SIDE || width as u64 > picture::MAX_SIDE {
        return Err(Error::Oversized);
    }
    picture::fits(width as u64, height as u64)?;
    let ratio = width as f64 / height as f64;
    let mut h = height;
    let mut w = width;
    if h > c::MAX_HEIGHT {
        h = c::MAX_HEIGHT;
        w = (h as f64 * ratio) as usize;
    }
    if w > c::MAX_WIDTH {
        w = c::MAX_WIDTH;
        h = (w as f64 / ratio) as usize;
    }
    if h == 0 || w == 0 {
        return Err(Error::ImageTooSmall);
    }
    Ok(Geometry {
        content: Size { h, w },
        padded: Size {
            h: h.next_multiple_of(16),
            w: w.next_multiple_of(64),
        },
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub geometry: Geometry,
    pub pixels: Vec<f32>,
    pub hash: u64,
}

/// Upstream: `processor.zig  pub fn prepare`.
pub fn prepare(bytes: &[u8]) -> Result<Prepared, Error> {
    let rgb = picture::decode(bytes).map_err(|e| match e {
        picture::Error::Oversized => Error::Oversized,
        picture::Error::OutOfMemory => Error::Invalid,
        _ => Error::Invalid,
    })?;
    prepare_rgb(&rgb)
}

/// Upstream: `processor.zig  pub fn prepareRgb`.
pub fn prepare_rgb(rgb: &Rgb) -> Result<Prepared, Error> {
    let g = geometry(rgb.height, rgb.width)?;
    if rgb.pixels.len() != rgb.height * rgb.width * 3 {
        return Err(Error::BadPixels);
    }
    let resized = picture_resample::resize_with(
        Kind::Pillow,
        Filter::Bilinear,
        View::of(&rgb.pixels, rgb.width, rgb.height),
        g.content.w,
        g.content.h,
    );
    let mut out = vec![0.0f32; g.patches() * 768];
    let table = normalization();
    let cols = g.padded.w / c::PATCH;
    for y in 0..g.padded.h {
        for x in 0..g.padded.w {
            let base = ((y / 16) * cols + x / 16) * 768 + (y % 16) * 16 + x % 16;
            for ch in 0..3 {
                let value = if y < g.content.h && x < g.content.w {
                    resized[(y * g.content.w + x) * 3 + ch]
                } else {
                    255
                };
                out[base + ch * 256] = table[ch][value as usize];
            }
        }
    }
    // Content dimensions affect positional sampling even when the padded grid is equal.
    let mut h = Wyhash::init(0x70_61_72_73_65);
    let mut bytes = Vec::with_capacity(out.len() * 4 + 32);
    for v in &out {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for v in [g.content.h, g.content.w, g.padded.h, g.padded.w] {
        bytes.extend_from_slice(&(v as u64).to_le_bytes());
    }
    h.update(&bytes);
    Ok(Prepared {
        geometry: g,
        pixels: out,
        hash: h.final_(),
    })
}

fn normalization() -> [[f32; 256]; 3] {
    let mut out = [[0.0f32; 256]; 3];
    for (ch, channel) in out.iter_mut().enumerate() {
        for (i, v) in channel.iter_mut().enumerate() {
            let rescaled = i as f32 / 255.0;
            *v = (rescaled - c::MEAN[ch]) / c::DEVIATION[ch];
        }
    }
    out
}
