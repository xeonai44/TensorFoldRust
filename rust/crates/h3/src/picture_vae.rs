//! MiniMax-H3-Image's VAE on the host: its config, the tile split and blend,
//! latent statistics, pixels, posterior.
//!
//! Port of `zig/src/families/h3/picture_vae.zig` (246 lines).

use serde_json::Value;

use crate::geometry;

/// The latent's channels (picture_vae.zig:5).
pub const LATENT_CHANNELS: usize = 24;
/// Pixels a latent cell covers a side (picture_vae.zig:7).
pub const CELL_PIXELS: usize = 16;
/// The decoder's transformer: 24 layers of 16 heads of 64, a gated FFN of
/// 4,096, 4 register tokens (picture_vae.zig:9).
pub const LAYERS: usize = 24;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 64;
pub const WIDTH: usize = HEADS * HEAD_DIM;
pub const FFN: usize = 4096;
pub const REGISTERS: usize = 4;
/// Rotated dims a head: `rope_dim_ratio` of the head; 8 frequencies an axis
/// over two axes (picture_vae.zig:16).
pub const ROTATED: usize = 32;
pub const AXIS_FREQS: usize = ROTATED / 4;
/// Every decoder norm's epsilon, and the encoder's GroupNorm's
/// (picture_vae.zig:19).
pub const EPS: f32 = 1e-5;
pub const GROUP_EPS: f32 = 1e-6;
/// ImageNet's statistics, which map decoded values to [0, 1] pixels and
/// pixels to the encoder's input (picture_vae.zig:22).
pub const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The VAE's refusals: its own, the tiles', the latent's, and the geometry's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    H3BadVaeConfig,
    H3UnsupportedVae,
    H3BadTiles,
    H3BadLatentLength,
    H3BufferSizeOverflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::H3BadVaeConfig => "H3BadVaeConfig",
            Error::H3UnsupportedVae => "H3UnsupportedVae",
            Error::H3BadTiles => "H3BadTiles",
            Error::H3BadLatentLength => "H3BadLatentLength",
            Error::H3BufferSizeOverflow => "H3BufferSizeOverflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<geometry::Error> for Error {
    fn from(e: geometry::Error) -> Self {
        match e {
            geometry::Error::H3BufferSizeOverflow => Error::H3BufferSizeOverflow,
            _ => Error::H3BadLatentLength,
        }
    }
}

/// `vae/config.json` at the released geometry: the latent statistics, the
/// tiles and the decoder's rotary theta (picture_vae.zig:26).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub mean: [f32; LATENT_CHANNELS],
    pub std: [f32; LATENT_CHANNELS],
    pub tile: usize,
    pub overlap: usize,
    pub rope_theta: f32,
}

/// A JSON number as f64 (picture_vae.zig:34).
fn number(v: &Value) -> Result<f64, Error> {
    v.as_f64().ok_or(Error::H3BadVaeConfig)
}

/// One required object field (picture_vae.zig:42).
fn get<'a>(o: &'a serde_json::Map<String, Value>, key: &str) -> Result<&'a Value, Error> {
    o.get(key).ok_or(Error::H3BadVaeConfig)
}

/// An integer field that must equal `want` (picture_vae.zig:46).
fn expect_int(o: &serde_json::Map<String, Value>, key: &str, want: i64) -> Result<(), Error> {
    if get(o, key)?.as_i64() != Some(want) {
        return Err(Error::H3UnsupportedVae);
    }
    Ok(())
}

/// A text field that must equal `want` (picture_vae.zig:51).
fn expect_text(o: &serde_json::Map<String, Value>, key: &str, want: &str) -> Result<(), Error> {
    if get(o, key)?.as_str() != Some(want) {
        return Err(Error::H3UnsupportedVae);
    }
    Ok(())
}

/// A boolean field that must equal `want` (picture_vae.zig:56).
fn expect_bool(o: &serde_json::Map<String, Value>, key: &str, want: bool) -> Result<(), Error> {
    if get(o, key)?.as_bool() != Some(want) {
        return Err(Error::H3UnsupportedVae);
    }
    Ok(())
}

/// Accepts `MiniMaxH3ImageVAE` at the released decoder and tiling, else an
/// error naming what differs (picture_vae.zig:62).
///
/// # Errors
/// [`Error::H3BadVaeConfig`] for a malformed document, [`Error::H3UnsupportedVae`]
/// for another geometry.
pub fn config(json: &str) -> Result<Config, Error> {
    let doc: Value = serde_json::from_str(json).map_err(|_| Error::H3BadVaeConfig)?;
    let o = doc.as_object().ok_or(Error::H3BadVaeConfig)?;
    expect_text(o, "_class_name", "MiniMaxH3ImageVAE")?;
    expect_int(o, "latent_channels", LATENT_CHANNELS as i64)?;
    expect_int(o, "vae_token_drop", 0)?;
    expect_bool(o, "vit_decoder_2d", true)?;
    expect_int(o, "vae_decoder_tiling", 1)?;
    let k = get(o, "vit_decoder_kwargs")?
        .as_object()
        .ok_or(Error::H3BadVaeConfig)?;
    for (key, want) in [
        ("num_layers", LAYERS),
        ("heads", HEADS),
        ("dim_head", HEAD_DIM),
    ] {
        expect_int(k, key, want as i64)?;
    }
    for (key, want) in [
        ("norm_type", "rms_norm"),
        ("qk_norm_type", "rms_norm"),
        ("ffn_activation_fn", "silu"),
    ] {
        expect_text(k, key, want)?;
    }
    expect_bool(k, "norm_affine", true)?;
    expect_bool(k, "qk_norm_affine", false)?;
    expect_bool(k, "ffn_use_gated", true)?;
    if number(get(k, "rope_dim_ratio")?)? != 0.5 {
        return Err(Error::H3UnsupportedVae);
    }
    let theta = number(get(k, "rope_theta")?)?;
    if !theta.is_finite() || theta <= 0.0 {
        return Err(Error::H3BadVaeConfig);
    }
    let mut c = Config {
        mean: [0.0; LATENT_CHANNELS],
        std: [0.0; LATENT_CHANNELS],
        tile: 0,
        overlap: 0,
        rope_theta: theta as f32,
    };
    for (key, target) in [("latents_mean", &mut c.mean), ("latents_std", &mut c.std)] {
        let list = get(o, key)?.as_array().ok_or(Error::H3BadVaeConfig)?;
        if list.len() != LATENT_CHANNELS {
            return Err(Error::H3BadVaeConfig);
        }
        for (d, v) in target.iter_mut().zip(list) {
            let f = number(v)?;
            if !f.is_finite() {
                return Err(Error::H3BadVaeConfig);
            }
            *d = f as f32;
        }
    }
    if c.std.iter().any(|s| *s <= 0.0) {
        return Err(Error::H3BadVaeConfig);
    }
    let tile = get(o, "vae_tile_size")?.as_i64();
    let overlap = get(o, "vae_tile_overlap_min")?.as_i64();
    let (Some(tile), Some(overlap)) = (tile, overlap) else {
        return Err(Error::H3BadVaeConfig);
    };
    if (tile as usize) < CELL_PIXELS
        || overlap < 0
        || overlap >= tile
        || tile % CELL_PIXELS as i64 != 0
        || overlap % CELL_PIXELS as i64 != 0
    {
        return Err(Error::H3BadVaeConfig);
    }
    c.tile = tile as usize;
    c.overlap = overlap as usize;
    Ok(c)
}

/// One tile of an axis: its first pixel, its length and its overlap with the
/// next tile (0 for the last) (picture_vae.zig:104).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub len: usize,
    pub overlap: usize,
}

/// An axis in tiles overlapping by at least `least`, the spare spread 16
/// pixels at a time from the first overlap (picture_vae.zig:107).
///
/// # Errors
/// [`Error::H3BadTiles`] for a misaligned or impossible tiling.
pub fn split(length: usize, tile: usize, least: usize) -> Result<Vec<Span>, Error> {
    if length == 0
        || length % CELL_PIXELS != 0
        || tile % CELL_PIXELS != 0
        || least % CELL_PIXELS != 0
        || least >= tile
    {
        return Err(Error::H3BadTiles);
    }
    if tile >= length {
        return Ok(vec![Span {
            start: 0,
            len: length,
            overlap: 0,
        }]);
    }
    let mut count = length.div_ceil(tile);
    while count * tile < (count - 1) * least + length {
        count += 1;
    }
    if count > geometry::TILE_MAX {
        return Err(Error::H3BadTiles);
    }
    let spare = (count * tile - (count - 1) * least - length) / CELL_PIXELS;
    let mut spans = Vec::with_capacity(count);
    let mut start: usize = 0;
    for i in 0..count {
        let last = i + 1 == count;
        let extra: usize = if last {
            0
        } else {
            spare / (count - 1) + usize::from(i < spare % (count - 1))
        };
        let overlap = if last { 0 } else { least + extra * CELL_PIXELS };
        spans.push(Span {
            start,
            len: tile,
            overlap,
        });
        start += tile - overlap;
    }
    Ok(spans)
}

/// Decoded tiles, row-major: the top band blended with the tile above, the
/// left band with the left one (both as decoded) (picture_vae.zig:131).
pub struct Assembler<'a> {
    rows: &'a [Span],
    cols: &'a [Span],
    channels: usize,
    out: &'a mut [f32],
    height: usize,
    width: usize,
    above: Vec<Vec<f32>>,
    current: Vec<Vec<f32>>,
    scratch: Vec<f32>,
}

impl<'a> Assembler<'a> {
    /// The assembler over `out`, its size from the spans
    /// (picture_vae.zig:142).
    ///
    /// # Errors
    /// [`Error::H3BadLatentLength`] for a wrong output length, or an
    /// overflow.
    pub fn init(
        rows: &'a [Span],
        cols: &'a [Span],
        channels: usize,
        out: &'a mut [f32],
    ) -> Result<Assembler<'a>, Error> {
        let height = rows[rows.len() - 1].start + rows[rows.len() - 1].len;
        let width = cols[cols.len() - 1].start + cols[cols.len() - 1].len;
        if out.len() != geometry::product(&[channels, height, width])? {
            return Err(Error::H3BadLatentLength);
        }
        let most = geometry::product(&[channels, rows[0].len, cols[0].len])?;
        let above = vec![vec![0.0; most]; cols.len()];
        let current = vec![vec![0.0; most]; cols.len()];
        Ok(Assembler {
            rows,
            cols,
            channels,
            out,
            height,
            width,
            above,
            current,
            scratch: vec![0.0; most],
        })
    }

    /// The fp32 weights of band row or column `p` of `extent`: the
    /// neighbour's `1 - p / e` and this tile's `p / e` (picture_vae.zig:157).
    #[must_use]
    pub fn weights(p: usize, extent: usize) -> [f32; 2] {
        let t = p as f64 / extent as f64;
        [(1.0 - t) as f32, t as f32]
    }

    /// Tile (r, c) as decoded; tiles must come in row-major order
    /// (picture_vae.zig:163).
    ///
    /// # Errors
    /// [`Error::H3BadLatentLength`] for a tile of the wrong size.
    pub fn place(&mut self, r: usize, c: usize, tile: &[f32]) -> Result<(), Error> {
        let th = self.rows[r].len;
        let tw = self.cols[c].len;
        if tile.len() != self.channels * th * tw {
            return Err(Error::H3BadLatentLength);
        }
        if c == 0 && r > 0 {
            std::mem::swap(&mut self.above, &mut self.current);
        }
        self.current[c][..tile.len()].copy_from_slice(tile);
        self.scratch[..tile.len()].copy_from_slice(tile);
        if r > 0 {
            let e = self.rows[r - 1].overlap;
            let up = &self.above[c];
            let uh = self.rows[r - 1].len;
            let t = &mut self.scratch[..tile.len()];
            for ch in 0..self.channels {
                for p in 0..e {
                    let w = Self::weights(p, e);
                    for x in 0..tw {
                        let at = (ch * th + p) * tw + x;
                        t[at] = up[(ch * uh + uh - e + p) * tw + x] * w[0] + t[at] * w[1];
                    }
                }
            }
        }
        if c > 0 {
            let e = self.cols[c - 1].overlap;
            let left = &self.current[c - 1];
            let lw = self.cols[c - 1].len;
            let t = &mut self.scratch[..tile.len()];
            for ch in 0..self.channels {
                for y in 0..th {
                    for p in 0..e {
                        let w = Self::weights(p, e);
                        let at = (ch * th + y) * tw + p;
                        t[at] = left[(ch * th + y) * lw + lw - e + p] * w[0] + t[at] * w[1];
                    }
                }
            }
        }
        let keep_h = th - self.rows[r].overlap;
        let keep_w = tw - self.cols[c].overlap;
        let t = &self.scratch[..tile.len()];
        for ch in 0..self.channels {
            for y in 0..keep_h {
                let to =
                    (ch * self.height + self.rows[r].start + y) * self.width + self.cols[c].start;
                self.out[to..][..keep_w].copy_from_slice(&t[(ch * th + y) * tw..][..keep_w]);
            }
        }
        Ok(())
    }
}

/// A normalised latent [24, rows, columns] to the VAE's raw latent, in
/// place: x * std + mean, f32 (picture_vae.zig:203).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for a length not a multiple of the
/// channels.
pub fn denormalize(c: &Config, latent: &mut [f32]) -> Result<(), Error> {
    if latent.len() % LATENT_CHANNELS != 0 {
        return Err(Error::H3BadLatentLength);
    }
    let plane = latent.len() / LATENT_CHANNELS;
    for ch in 0..LATENT_CHANNELS {
        for v in &mut latent[ch * plane..][..plane] {
            *v = *v * c.std[ch] + c.mean[ch];
        }
    }
    Ok(())
}

/// The inverse, in place: (x - mean) / std, f32 (picture_vae.zig:212).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for a length not a multiple of the
/// channels.
pub fn normalize(c: &Config, latent: &mut [f32]) -> Result<(), Error> {
    if latent.len() % LATENT_CHANNELS != 0 {
        return Err(Error::H3BadLatentLength);
    }
    let plane = latent.len() / LATENT_CHANNELS;
    for ch in 0..LATENT_CHANNELS {
        for v in &mut latent[ch * plane..][..plane] {
            *v = (*v - c.mean[ch]) / c.std[ch];
        }
    }
    Ok(())
}

/// A [0, 1] value as a byte: x * 255 clamped, then truncated, not rounded
/// (picture_vae.zig:221).
#[must_use]
pub fn quantise(x: f32) -> u8 {
    (x * 255.0).clamp(0.0, 255.0) as u8
}

/// One decoded value of channel `ch` mapped to [0, 1] with ImageNet's
/// statistics, clamped, then quantised (picture_vae.zig:226).
#[must_use]
pub fn byte(decoded: f32, ch: usize) -> u8 {
    quantise((decoded * PIXEL_STD[ch] + PIXEL_MEAN[ch]).clamp(0.0, 1.0))
}

/// Decoded [3, height, width] f32 to RGB bytes [height, width, 3]
/// (picture_vae.zig:231).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for mismatched lengths.
pub fn pixels(decoded: &[f32], h: usize, w: usize, rgb: &mut [u8]) -> Result<(), Error> {
    let plane = geometry::product(&[h, w])?;
    if decoded.len() != 3 * plane || rgb.len() != 3 * plane {
        return Err(Error::H3BadLatentLength);
    }
    for ch in 0..3 {
        for i in 0..plane {
            rgb[3 * i + ch] = byte(decoded[ch * plane + i], ch);
        }
    }
    Ok(())
}

/// The fp16 bits of a value, round to nearest even. Rust's f16 is unstable,
/// so the port keeps u16 bits; [`tensorfold_core::tfq4_format::half_to_f32`]
/// decodes them.
#[must_use]
pub fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mantissa = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mantissa != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1F {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mantissa | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half = (m >> shift) as u16;
        let rem = m & ((1 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let up = rem > halfway || (rem == halfway && half & 1 == 1);
        return sign | (half + u16::from(up));
    }
    let half = ((half_exp as u16) << 10) | (mantissa >> 13) as u16;
    let rem = mantissa & 0x1FFF;
    let up = rem > 0x1000 || (rem == 0x1000 && half & 1 == 1);
    sign | (half + u16::from(up))
}

/// The encoder's posterior sample: mean + exp(0.5 * clamp(logvar, -30, 20))
/// * noise, kept as fp16 does (picture_vae.zig:240).
///
/// # Errors
/// [`Error::H3BadLatentLength`] for mismatched lengths.
pub fn posterior(
    mean: &[f32],
    logvar: &[f32],
    noise: &[f32],
    out: &mut [f32],
) -> Result<(), Error> {
    if mean.len() != logvar.len() || mean.len() != noise.len() || mean.len() != out.len() {
        return Err(Error::H3BadLatentLength);
    }
    for ((o, m), (lv, n)) in out.iter_mut().zip(mean).zip(logvar.iter().zip(noise)) {
        let s = (0.5 * lv.clamp(-30.0, 20.0)).exp();
        *o = tensorfold_core::tfq4_format::half_to_f32(f16_bits(m + s * n));
    }
    Ok(())
}
