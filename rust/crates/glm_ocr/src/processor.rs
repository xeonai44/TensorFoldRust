//! GLM46V's image geometry, Torch uint8 bicubic, fused normalization and
//! grouped temporal patches.
//!
//! Port of `zig/src/families/glm_ocr/processor.zig` (116 lines).

use tensorfold_core::picture::{self, Rgb};
use tensorfold_core::picture_resample::{self, Kind, View};
use tensorfold_core::wyhash::Wyhash;

use crate::config as c;

const OUTPUT_SIDE: u64 = 16384;
const OUTPUT_PIXELS: u64 = c::MAX_PIXELS / c::TEMPORAL as u64;
const INPUT_PIXELS: u64 = 32 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    Oversized,
    BadPixels,
    AspectRatio,
    ImageBudget,
    ContextExceeded,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::Invalid => "Invalid",
            Error::Oversized => "Oversized",
            Error::BadPixels => "BadPixels",
            Error::AspectRatio => "AspectRatio",
            Error::ImageBudget => "ImageBudget",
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

fn fits_limits(side: u64, pixels: u64, width: usize, height: usize) -> Result<(), Error> {
    viewing(side, pixels, width, height)
}

fn viewing(side: u64, pixels: u64, width: usize, height: usize) -> Result<(), Error> {
    let w = width as u64;
    let h = height as u64;
    if w == 0 || h == 0 {
        return Err(Error::Invalid);
    }
    if w > side || h > side {
        return Err(Error::Oversized);
    }
    if w.saturating_mul(h) > pixels {
        return Err(Error::Oversized);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub h: usize,
    pub w: usize,
}

impl Geometry {
    #[must_use]
    pub fn patches(&self) -> usize {
        (self.h / c::PATCH) * (self.w / c::PATCH)
    }

    #[must_use]
    pub fn tokens(&self) -> usize {
        self.patches() / (c::MERGE * c::MERGE)
    }

    /// Upstream: `processor.zig  pub fn fits`.
    pub fn fits(&self, max_tokens: usize, text: usize, window: usize) -> Result<(), Error> {
        if self.tokens() > max_tokens {
            return Err(Error::ImageBudget);
        }
        if window > c::CONTEXT || self.tokens() > window || text > window - self.tokens() {
            return Err(Error::ContextExceeded);
        }
        Ok(())
    }
}

fn round_even(v: f64) -> f64 {
    let base = v.floor();
    let fraction = v - base;
    if fraction == 0.5 {
        return base + (base % 2.0);
    }
    v.round()
}

/// Upstream: `processor.zig  pub fn geometry`.
pub fn geometry(height: usize, width: usize) -> Result<Geometry, Error> {
    if height == 0 || width == 0 {
        return Err(Error::Invalid);
    }
    if height as u64 > picture::MAX_SIDE || width as u64 > picture::MAX_SIDE {
        return Err(Error::Oversized);
    }
    fits_limits(picture::MAX_SIDE, INPUT_PIXELS, width, height)?;
    let mut h = height as f64;
    let mut w = width as f64;
    let factor = (c::PATCH * c::MERGE) as f64;
    if h < factor || w < factor {
        let scale = (factor / h).max(factor / w);
        h = (h * scale).trunc();
        w = (w * scale).trunc();
    }
    if h.max(w) / h.min(w) > 200.0 {
        return Err(Error::AspectRatio);
    }
    let mut hb = round_even(h / factor) * factor;
    let mut wb = round_even(w / factor) * factor;
    let area = c::TEMPORAL as f64 * h * w;
    if c::TEMPORAL as f64 * hb * wb > c::MAX_PIXELS as f64 {
        let beta = (area / c::MAX_PIXELS as f64).sqrt();
        hb = (h / beta / factor).floor().mul_add(factor, 0.0).max(factor);
        wb = (w / beta / factor).floor().mul_add(factor, 0.0).max(factor);
    } else if c::TEMPORAL as f64 * hb * wb < c::MIN_PIXELS as f64 {
        let beta = (c::MIN_PIXELS as f64 / (c::TEMPORAL as f64 * h * w)).sqrt();
        hb = (h * beta / factor).ceil() * factor;
        wb = (w * beta / factor).ceil() * factor;
    }
    let g = Geometry {
        h: hb as usize,
        w: wb as usize,
    };
    viewing(OUTPUT_SIDE, OUTPUT_PIXELS, g.w, g.h)?;
    Ok(g)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub geometry: Geometry,
    pub pixels: Vec<f32>,
    pub hash: u64,
}

/// Upstream: `processor.zig  pub fn prepareRgb`.
pub fn prepare_rgb(rgb: &Rgb, max_tokens: usize) -> Result<Prepared, Error> {
    let g = geometry(rgb.height, rgb.width)?;
    g.fits(max_tokens, 0, c::CONTEXT)?;
    if rgb.pixels.len() != rgb.height * rgb.width * 3 {
        return Err(Error::BadPixels);
    }
    let resized = picture_resample::resize(
        Kind::Torch,
        View::of(&rgb.pixels, rgb.width, rgb.height),
        g.w,
        g.h,
    );
    let mut out = vec![0.0f32; g.patches() * c::PATCH_VALUES];
    let table = normalization();
    let grid_w = g.w / c::PATCH;
    for y in 0..g.h {
        for x in 0..g.w {
            let py = y / c::PATCH;
            let px = x / c::PATCH;
            let row = ((py / c::MERGE) * (grid_w / c::MERGE) + px / c::MERGE) * 4
                + (py % 2) * 2
                + px % 2;
            let base = row * c::PATCH_VALUES + (y % c::PATCH) * c::PATCH + x % c::PATCH;
            for ch in 0..3 {
                for t in 0..c::TEMPORAL {
                    out[base + (ch * c::TEMPORAL + t) * c::PATCH * c::PATCH] =
                        table[ch][resized[(y * g.w + x) * 3 + ch] as usize];
                }
            }
        }
    }
    let mut hash = Wyhash::init(0x676c_6d6f_6372);
    let mut bytes = Vec::with_capacity(out.len() * 4 + 16);
    for v in &out {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for v in [g.h, g.w] {
        bytes.extend_from_slice(&(v as u64).to_le_bytes());
    }
    hash.update(&bytes);
    Ok(Prepared {
        geometry: g,
        pixels: out,
        hash: hash.final_(),
    })
}

fn normalization() -> [[f32; 256]; 3] {
    let mut out = [[0.0f32; 256]; 3];
    for (ch, channel) in out.iter_mut().enumerate() {
        let mean = c::MEAN[ch] * 255.0;
        let scale = c::DEVIATION[ch] * 255.0;
        for (i, v) in channel.iter_mut().enumerate() {
            *v = (i as f32 - mean) / scale;
        }
    }
    out
}
