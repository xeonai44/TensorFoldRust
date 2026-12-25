//! Inkling 2's image processor for the Metal tower: merge-block patches,
//! resized only to fit the token budget.
//!
//! Port of `zig/src/families/inkling2/metal/vision_image.zig` (109 lines).
//!
//! Documented gap: `prepare` (PNG/JPEG/WebP decode through `image.zig` /
//! `core.picture`) is not ported because this crate has no picture decoder
//! dependency; `from_rgb`, `patchify`, `fit` and the torch bicubic resize are
//! pure host code and are fully ported. Skipped upstream tests: the
//! position-tap rotary table lives in `vision_tables.zig` (not ported), the
//! image digest helper lives in `images.zig` (not ported), and the
//! `prepare`-based PNG/JPEG/EXIF tests need that decoder.

/// The tower's native patch side, the merge side, and so the pixels one image
/// token covers (40 x 40).
pub const PATCH: u32 = 20;
pub const MERGE: u32 = 2;
pub const CELL: usize = 40;
/// The learned position table's side.
pub const GRID: u32 = 32;
/// One patch's values: rows, columns, channels (HWC), the order the patch
/// projection's weight reads.
pub const PATCH_WIDTH: usize = 3 * PATCH as usize * PATCH as usize;
/// One token's values: its 4 patches in merge-block order (row, column), each
/// `patch_width`.
pub const TOKEN_WIDTH: usize = MERGE as usize * MERGE as usize * PATCH_WIDTH;

/// The processor's rescale factor and mean / std (all channels), applied as
/// two roundings like the reference.
const RESCALE: f32 = 0.003_921_569;
const MEAN: f32 = 0.5;
const STD_DEV: f32 = 0.5;
const PAD_VALUE: f32 = -1.0;

/// Why the processor refused the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoImageBudget,
    Invalid,
    Oversized,
    Animated,
    CmykJpeg,
    NoJpegLibrary,
    JpegLibraryVersion,
    NoWebpLibrary,
    WebpLibraryVersion,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoImageBudget => "NoImageBudget",
            Error::Invalid => "Invalid",
            Error::Oversized => "Oversized",
            Error::Animated => "Animated",
            Error::CmykJpeg => "CmykJpeg",
            Error::NoJpegLibrary => "NoJpegLibrary",
            Error::JpegLibraryVersion => "JpegLibraryVersion",
            Error::NoWebpLibrary => "NoWebpLibrary",
            Error::WebpLibraryVersion => "WebpLibraryVersion",
        })
    }
}

impl std::error::Error for Error {}

/// Oriented RGB pixels (three bytes a pixel).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

/// An image as tower input: `tokens` = gh * gw rows of the language model's,
/// `pixels` = tokens * token_width f32.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
}

/// The words for a refusal the server cannot word itself.
///
/// Upstream: `vision_image.zig:40  pub fn problem`.
pub fn problem(err: Error) -> Option<&'static str> {
    match err {
        Error::NoImageBudget => Some("the request has no image token budget left"),
        Error::CmykJpeg => {
            Some("CMYK JPEG images are unsupported here; send an RGB or grayscale JPEG, or a PNG")
        }
        Error::NoJpegLibrary => Some(
            "libturbojpeg.0.dylib is required for JPEG inputs (--vision); install libjpeg-turbo 3.1.4.1 and set TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path",
        ),
        Error::JpegLibraryVersion => Some(
            "JPEG images need libjpeg-turbo 3.1.4.1 (libturbojpeg); the library has another release, whose pixels can differ; libturbojpeg.0.dylib is required for JPEG inputs (--vision); install libjpeg-turbo 3.1.4.1 and set TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path",
        ),
        Error::NoWebpLibrary => Some(
            "libwebpdecoder.3.dylib is required for WebP inputs (--vision); install libwebp 1.6.0 and set TENSORFOLD_LIBWEBP to its decoder file, or put it on the documented loader path",
        ),
        Error::WebpLibraryVersion => Some(
            "WebP images need libwebp 1.6.0 (libwebpdecoder); the library has another release, whose pixels can differ; libwebpdecoder.3.dylib is required for WebP inputs (--vision); install libwebp 1.6.0 and set TENSORFOLD_LIBWEBP to its decoder file, or put it on the documented loader path",
        ),
        _ => None,
    }
}

fn cells(n: usize) -> usize {
    n.div_ceil(CELL)
}

/// Image tokens an image of this pixel size takes: its 40-pixel cells.
///
/// Upstream: `image.zig:41  pub fn tokensFor`.
pub fn tokens_of(w: usize, h: usize) -> usize {
    cells(h) * cells(w)
}

/// The patches of `rgb` (w x h, three bytes a pixel) padded to whole cells, in
/// token raster and merge-block order.
///
/// Upstream: `vision_image.zig:50  pub fn patchify`.
pub fn patchify(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let rows = cells(h);
    let cols = cells(w);
    let mut out = vec![0f32; rows * cols * TOKEN_WIDTH];
    for tr in 0..rows {
        for tc in 0..cols {
            let token = &mut out[(tr * cols + tc) * TOKEN_WIDTH..][..TOKEN_WIDTH];
            for q in 0..(MERGE as usize * MERGE as usize) {
                let y0 = tr * CELL + (q / MERGE as usize) * PATCH as usize;
                let x0 = tc * CELL + (q % MERGE as usize) * PATCH as usize;
                let dst = &mut token[q * PATCH_WIDTH..][..PATCH_WIDTH];
                for py in 0..PATCH as usize {
                    for px in 0..PATCH as usize {
                        for c in 0..3usize {
                            let y = y0 + py;
                            let x = x0 + px;
                            let v: f32 = if y < h && x < w {
                                f32::from(rgb[(y * w + x) * 3 + c])
                            } else {
                                PAD_VALUE
                            };
                            dst[(py * PATCH as usize + px) * 3 + c] =
                                (v * RESCALE - MEAN) / STD_DEV;
                        }
                    }
                }
            }
        }
    }
    out
}

/// The largest size within `budget` tokens that keeps the aspect: only an
/// over-budget image is resized.
///
/// Upstream: `vision_image.zig:73  fn fit`.
pub fn fit(w: usize, h: usize, budget: usize) -> [usize; 2] {
    if cells(w) * cells(h) <= budget {
        return [w, h];
    }
    let scale = ((budget * CELL * CELL) as f64 / (w * h) as f64).sqrt();
    let mut nw = 1.max((w as f64 * scale).floor() as usize);
    let mut nh = 1.max((h as f64 * scale).floor() as usize);
    while cells(nw) * cells(nh) > budget {
        if nw >= nh && nw > 1 {
            nw -= 1;
        } else if nh > 1 {
            nh -= 1;
        } else {
            break;
        }
    }
    [nw, nh]
}

/// Oriented RGB to tower input within `max_tokens`; the hash covers
/// `bytes_hash` and the grid.
///
/// Upstream: `vision_image.zig:87  pub fn fromRgb`.
pub fn from_rgb(rgb: &Rgb, bytes_hash: u64, max_tokens: u32) -> Result<Prepared, Error> {
    if max_tokens == 0 {
        return Err(Error::NoImageBudget);
    }
    let size = fit(rgb.width, rgb.height, max_tokens as usize);
    let resized;
    let pixels: &[u8] = if size[0] != rgb.width || size[1] != rgb.height {
        resized = resize_torch(&rgb.pixels, rgb.width, rgb.height, size[0], size[1]);
        &resized
    } else {
        &rgb.pixels
    };
    let gh = cells(size[1]) as u32;
    let gw = cells(size[0]) as u32;
    let out = patchify(pixels, size[0], size[1]);
    Ok(Prepared {
        pixels: out,
        gh,
        gw,
        tokens: gh * gw,
        hash: identity_with_grid(bytes_hash, [gh, gw]),
    })
}

/// The `picture_identity.with_grid` 62-bit hash, computed locally (SHA-256).
fn identity_with_grid(bytes_id: u64, grid: [u32; 2]) -> u64 {
    let mut msg = Vec::with_capacity(16);
    msg.extend_from_slice(&bytes_id.to_ne_bytes());
    for g in grid {
        msg.extend_from_slice(&g.to_ne_bytes());
    }
    let d = sha256(&msg);
    let v = u64::from_le_bytes(d[0..8].try_into().expect("8 bytes"));
    v & ((1u64 << 62) - 1)
}

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bitlen = (data.len() as u64) * 8;
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(word.try_into().expect("4 bytes"));
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(add);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..][..4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// --- torch's antialiased bicubic resize (compiled into this module so the
// crate stays dependency-free; port of core picture/resample.zig's integer
// path) ---

#[derive(Clone, Debug, PartialEq)]
struct Weights {
    first: Vec<usize>,
    count: Vec<usize>,
    real: Vec<f64>,
    size: usize,
}

fn cubic(x0: f64) -> f64 {
    let a = -0.5;
    let x = x0.abs();
    if x < 1.0 {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if x < 2.0 {
        return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    }
    0.0
}

impl Weights {
    fn init(in_: usize, out: usize) -> Weights {
        let scale = in_ as f64 / out as f64;
        let stretch = scale.max(1.0);
        let support = 2.0 * stretch;
        let inv = 1.0 / stretch;
        let size = support.ceil() as usize * 2 + 1;
        let mut first = vec![0usize; out];
        let mut count = vec![0usize; out];
        let mut real = vec![0f64; out * size];
        for i in 0..out {
            let center = (i as f64 + 0.5) * scale;
            let lo = (center - support + 0.5).max(0.0) as usize;
            let hi = ((center + support + 0.5) as usize).min(in_);
            first[i] = lo;
            count[i] = hi.saturating_sub(lo).min(size);
            let k = &mut real[i * size..][..count[i]];
            let mut total = 0.0;
            for (j, v) in k.iter_mut().enumerate() {
                *v = cubic(((lo + j) as f64 - center + 0.5) * inv);
                total += *v;
            }
            if total != 0.0 {
                for v in k.iter_mut() {
                    *v /= total;
                }
            }
        }
        Weights {
            first,
            count,
            real,
            size,
        }
    }
}

struct Taps {
    first: Vec<usize>,
    count: Vec<usize>,
    weights: Vec<i32>,
    size: usize,
    bits: u32,
}

impl Taps {
    fn init(in_: usize, out: usize) -> Taps {
        let f = Weights::init(in_, out);
        let mut most: f64 = 0.0;
        for &v in &f.real {
            most = most.max(v.abs());
        }
        let mut bits: u32 = 0;
        while bits < 22 && ((0.5 + most * ((2u32 << bits) as f64)) as i64) < (1 << 15) {
            bits += 1;
        }
        let one = (1u32 << bits) as f64;
        let weights: Vec<i32> = f
            .real
            .iter()
            .map(|&v| {
                (if v < 0.0 {
                    -0.5 + v * one
                } else {
                    0.5 + v * one
                }) as i32
            })
            .collect();
        Taps {
            first: f.first,
            count: f.count,
            weights,
            size: f.size,
            bits,
        }
    }

    fn at(&self, i: usize) -> (usize, &[i32]) {
        (
            self.first[i],
            &self.weights[i * self.size..][..self.count[i]],
        )
    }

    fn half(&self) -> i64 {
        if self.bits == 0 {
            0
        } else {
            1i64 << (self.bits - 1)
        }
    }

    fn round(&self, acc: i64) -> u8 {
        (acc >> self.bits).clamp(0, 255) as u8
    }
}

fn width_pass(src: &[u8], sw: usize, sh: usize, w: usize, dst: &mut [u8]) {
    let taps = Taps::init(sw, w);
    for y in 0..sh {
        let row = &src[y * sw * 3..][..sw * 3];
        let to = &mut dst[y * w * 3..][..w * 3];
        for x in 0..w {
            let (first, k) = taps.at(x);
            for c in 0..3 {
                let mut acc = taps.half();
                for (j, &kv) in k.iter().enumerate() {
                    acc += i64::from(row[(first + j) * 3 + c]) * i64::from(kv);
                }
                to[x * 3 + c] = taps.round(acc);
            }
        }
    }
}

fn height_pass(src: &[u8], sw: usize, sh: usize, w: usize, h: usize, out: &mut [u8]) {
    let taps = Taps::init(sh, h);
    for y in 0..h {
        let (first, k) = taps.at(y);
        let to = &mut out[y * w * 3..][..w * 3];
        for (i, o) in to.iter_mut().enumerate() {
            let mut acc = taps.half();
            for (j, &kv) in k.iter().enumerate() {
                acc += i64::from(src[(first + j) * sw * 3 + i]) * i64::from(kv);
            }
            *o = taps.round(acc);
        }
    }
}

fn resize_torch(src: &[u8], sw: usize, sh: usize, w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    if w == sw {
        if h == sh {
            out.copy_from_slice(src);
        } else {
            height_pass(src, sw, sh, w, h, &mut out);
        }
        return out;
    }
    if h == sh {
        width_pass(src, sw, sh, w, &mut out);
        return out;
    }
    let mut wide = vec![0u8; w * sh * 3];
    width_pass(src, sw, sh, w, &mut wide);
    height_pass(&wide, w, sh, w, h, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    fn rgb_image(w: usize, h: usize) -> Rgb {
        let mut px = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                px[(y * w + x) * 3] = (x * 255 / (w - 1).max(1)) as u8;
                px[(y * w + x) * 3 + 1] = (y * 255 / (h - 1).max(1)) as u8;
                px[(y * w + x) * 3 + 2] = ((x + y) % 256) as u8;
            }
        }
        Rgb {
            width: w,
            height: h,
            pixels: px,
        }
    }

    #[test]
    fn the_processor_pads_to_40_pixel_cells_with_minus_1_normalizes_to_minus_1_to_1_and_orders_merge_blocks_then_patches()
     {
        // Upstream vision_image_test.zig:29
        assert_eq!(tokens_of(41, 40), 2);
        assert_eq!(tokens_of(40, 40), 1);
        assert_eq!(tokens_of(81, 80), 6);
        let rgb = rgb_image(50, 30);
        let p = from_rgb(&rgb, 7, 16).unwrap();
        assert_eq!(p.gh, 1);
        assert_eq!(p.gw, 2);
        assert_eq!(p.pixels.len(), 2 * TOKEN_WIDTH);
        // token 0, patch 0 (rows 0..19, cols 0..19), pixel (0, 0) channel 0: byte 0 -> -1
        assert_eq!(p.pixels[0], -1.0);
        // token 0, patch 1 = columns 20.., pixel (0, 0): x = 20 of 50 -> byte 20 * 255 / 49
        let byte = ((20 * 255 / 49) as f32) / 255.0 * 2.0 - 1.0;
        assert!((byte - p.pixels[PATCH_WIDTH]).abs() <= 1e-6);
        // token 0, patch 2 starts at row 20 of a 30-high image: its rows 10.. are padding
        let pad = (-1.0f32 / 255.0 - 0.5) / 0.5;
        assert!((pad - p.pixels[2 * PATCH_WIDTH + (10 * PATCH as usize) * 3]).abs() <= 1e-6);
        // the same image under a one-token budget is resized to fit, aspect kept
        let small = from_rgb(&rgb, 7, 1).unwrap();
        assert_eq!(small.tokens, 1);
        assert!(small.hash != p.hash);
        assert_eq!(from_rgb(&rgb, 7, 0), Err(Error::NoImageBudget));
        assert!(problem(Error::NoImageBudget).is_some());
    }

    #[test]
    fn minis_vision_config_is_the_tower_this_engine_runs_23_layers_16_heads_of_64_patch_20_merge_2_1e_5_norms()
     {
        // Upstream vision_image_test.zig:79
        let json = include_bytes!("../../tests/fixtures/mini_config.json");
        let mut why = config::Why::default();
        let c = config::parse(json, &mut why).expect("mini config").vision;
        assert_eq!(c.hidden, 1024);
        assert_eq!(c.layers, 23);
        assert_eq!(c.heads, 16);
        assert_eq!(c.patch, PATCH);
        assert_eq!(c.merge, MERGE);
        assert_eq!(c.grid, GRID);
        assert_eq!(c.mlp_ratio, 4);
        assert_eq!(c.proj_hidden, 4096);
        assert_eq!(c.text_hidden, 2304);
        assert_eq!(PATCH_WIDTH, 1200);
    }
}
