//! Image bytes to the tower's inputs as DeepSeek's `image_processor.py` makes
//! them: decode, resize, pad, patches.
//!
//! Port of `zig/src/families/deepseek_v41/metal/vision_prepare.zig` (122
//! lines); the inline test (`:93`) is mirrored and the uncompressed-PNG test
//! writer is ported. Labelled adaptations: `std.Io`/`gpa` parameters are
//! dropped (decode through `tensorfold_core::picture`, resample through
//! `tensorfold_core::picture_resample`, owned buffers via `Vec`), identity
//! through `tensorfold_core::picture_identity`, and the config is the small
//! [`crate::vision::Config`] host subset. No fixture files are involved
//! (`solid_png` builds its PNG in the test).

use tensorfold_core::picture::{self, Rgb};
use tensorfold_core::picture_identity;
use tensorfold_core::picture_resample::{self, View};

use crate::vision;
use crate::vision_prep as prep;

/// An image for the tower (`PreparedImage`'s fields): patches on bf16's grid,
/// their grid, span tokens, identity.
///
/// Upstream: `vision_prepare.zig:9  pub const Prepared`.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
}

/// Why an image was refused.
///
/// Upstream: `vision_prepare.zig:11  pub const Error` (`picture.Error` plus
/// `OutOfMemory` and `TooFewTokens`). Rust aborts on allocation failure, so
/// [`Error::OutOfMemory`] stays only for upstream's wording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Picture(picture::Error),
    OutOfMemory,
    TooFewTokens,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Picture(e) => write!(f, "{e}"),
            Error::OutOfMemory => f.write_str("OutOfMemory"),
            Error::TooFewTokens => f.write_str("TooFewTokens"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Picture(e) => Some(e),
            _ => None,
        }
    }
}

impl From<picture::Error> for Error {
    fn from(e: picture::Error) -> Error {
        Error::Picture(e)
    }
}

/// The family tag of an image's identity: DeepSeek V4.1's vision rows.
///
/// Upstream: `vision_prepare.zig:14  const tag`.
const TAG: u64 = 0x6473_7634_3176;

/// `bytes` (PNG, JPEG or WebP) prepared within `max_tokens` span tokens (and
/// the checkpoint's own limit).
///
/// Upstream: `vision_prepare.zig:17  pub fn prepare`.
///
/// # Errors
/// [`Error::TooFewTokens`] for a budget below five tokens, or the picture
/// decoder's refusal.
pub fn prepare(bytes: &[u8], max_tokens: u32, cfg: vision::Config) -> Result<Prepared, Error> {
    let mut c = cfg;
    c.max_tokens = max_tokens.min(cfg.max_tokens);
    if c.max_tokens < 5 {
        return Err(Error::TooFewTokens);
    }
    let src: Rgb = picture::decode(bytes)?;
    let pl = prep::plan(src.width as u32, src.height as u32, c);
    let mut canvas = vec![0u8; pl.height as usize * pl.width as usize * 3];
    let view = View::of(&src.pixels, src.width, src.height);
    if let Some(r) = c.max_wh_ratio {
        if src.width >= r as usize * src.height {
            // the direct resize of a very wide image
            picture_resample::into(
                picture_resample::Kind::Pillow,
                view,
                pl.width as usize,
                pl.height as usize,
                &mut canvas,
            );
            return finish(&canvas, pl, bytes, c);
        }
    }
    // ImageOps.pad: fit inside, centered on gray 127
    let fit = prep::contain(src.width as u32, src.height as u32, pl.width, pl.height);
    canvas.fill(127);
    let mut resized = vec![0u8; fit[0] as usize * fit[1] as usize * 3];
    picture_resample::into(
        picture_resample::Kind::Pillow,
        view,
        fit[0] as usize,
        fit[1] as usize,
        &mut resized,
    );
    let x0: usize = if fit[0] != pl.width {
        prep::pad_offset(pl.width - fit[0]) as usize
    } else {
        0
    };
    let y0: usize = if fit[0] == pl.width && fit[1] != pl.height {
        prep::pad_offset(pl.height - fit[1]) as usize
    } else {
        0
    };
    let row_bytes = fit[0] as usize * 3;
    for y in 0..fit[1] as usize {
        let dst = ((y0 + y) * pl.width as usize + x0) * 3;
        canvas[dst..dst + row_bytes].copy_from_slice(&resized[y * row_bytes..][..row_bytes]);
    }
    finish(&canvas, pl, bytes, c)
}

/// Upstream: `vision_prepare.zig:44  fn finish`.
fn finish(
    canvas: &[u8],
    pl: prep::Plan,
    bytes: &[u8],
    c: vision::Config,
) -> Result<Prepared, Error> {
    let mut px = vec![0f32; pl.vit_h as usize * pl.vit_w as usize * c.patch_values() as usize];
    prep::patches(canvas, pl.height, pl.width, c.patch, &mut px);
    let grid = [pl.vit_h, pl.vit_w];
    Ok(Prepared {
        pixels: px,
        gh: pl.vit_h,
        gw: pl.vit_w,
        tokens: prep::span_tokens(pl.llm_h, pl.llm_w),
        hash: picture_identity::with_grid(picture_identity::of_bytes(TAG, bytes), grid),
    })
}

/// The IEEE CRC-32 (`std.hash.Crc32`).
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb8_8320 } else { 0 };
        }
    }
    !crc
}

/// `std.hash.Adler32`.
fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in bytes {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    let mut full = Vec::with_capacity(4 + body.len());
    full.extend_from_slice(kind);
    full.extend_from_slice(body);
    out.extend_from_slice(&crc32(&full).to_be_bytes());
}

/// A PNG of one colour: stored (uncompressed) deflate blocks, so the test
/// needs no encoder.
///
/// Upstream: `vision_prepare.zig:52  pub fn solidPng`.
#[must_use]
pub fn solid_png(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    let row = 1 + 3 * w as usize;
    let mut raw = vec![0u8; row * h as usize];
    for y in 0..h as usize {
        raw[y * row] = 0;
        for x in 0..w as usize {
            raw[y * row + 1 + 3 * x..][..3].copy_from_slice(&rgb);
        }
    }
    let mut z: Vec<u8> = Vec::new();
    z.extend_from_slice(&[0x78, 0x01]);
    let mut at: usize = 0;
    while at < raw.len() {
        let n = (raw.len() - at).min(65535) as u16;
        let last = at + n as usize == raw.len();
        z.push(u8::from(last));
        z.extend_from_slice(&n.to_le_bytes());
        z.extend_from_slice(&(!n).to_le_bytes());
        z.extend_from_slice(&raw[at..][..n as usize]);
        at += n as usize;
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8..13].copy_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", b"");
    out
}

/// `weights.zig:57  bf16Round`: round fp32 to bf16 bits, NaN canonical.
#[cfg(test)]
fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return 0x7fc0;
    }
    ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
}

#[cfg(test)]
fn bf(v: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(v)) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `vision_prepare.zig:93  test "prepare: a 60x50 image grows to
    /// 602x502 inside 602x504, padded one row top and bottom with gray 127"`.
    #[test]
    fn prepare_a_60x50_image_grows_to_602x502_inside_602x504_padded_one_row_top_and_bottom_with_gray_127()
     {
        let png = solid_png(60, 50, [200, 100, 50]);
        let cfg = vision::Config::default();
        let p = prepare(&png, 1024, cfg).expect("prepare succeeds");
        assert_eq!(36, p.gh);
        assert_eq!(43, p.gw);
        assert_eq!(prep::span_tokens(12, 15), p.tokens);
        let gray = bf((127.0 / 255.0 - 0.5) / 0.5);
        let want = [
            bf((200.0 / 255.0 - 0.5) / 0.5),
            bf((100.0 / 255.0 - 0.5) / 0.5),
            bf((50.0 / 255.0 - 0.5) / 0.5),
        ];
        let pp: usize = 14 * 14;
        // patch (0, 0): pixel row 0 is the pad, row 1 the image; patch (35, 0): row 12 the image, row 13 the pad
        for c in 0..3 {
            assert_eq!(gray, p.pixels[c * pp]);
            assert_eq!(want[c], p.pixels[c * pp + 14]);
            let last = (35 * 43) * 3 * pp;
            assert_eq!(want[c], p.pixels[last + c * pp + 12 * 14]);
            assert_eq!(gray, p.pixels[last + c * pp + 13 * 14]);
        }
        let again = prepare(&png, 1024, cfg).expect("prepare succeeds again");
        assert_eq!(p.hash, again.hash);
        // a smaller budget shrinks the grid and changes the identity
        let small = prepare(&png, 100, cfg).expect("small budget prepares");
        assert!(small.tokens <= 100 && small.hash != p.hash);
        assert_eq!(Err(Error::TooFewTokens), prepare(&png, 4, cfg));
    }
}
