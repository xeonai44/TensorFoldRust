//! A raw photo to IdolPipeline.preprocess's 1024 x 1024 picture (BiRefNet's
//! alpha unless real), and a PNG writer.
//!
//! Port of `zig/src/families/idol/photo.zig` (120 lines). The pure host side
//! is ported here: the photo-extension predicate, the timing record and the
//! stored-deflate PNG writer. Gap: `preprocess` (Metal BiRefNet background
//! removal) is not ported.

use std::path::Path;

/// Seconds of each step (preprocess: all of it but the load, set by the
/// caller), the Metal bytes BiRefNet held.
///
/// Upstream: `photo.zig:8  pub const Timing`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub decode: f64,
    pub load: f64,
    pub birefnet: f64,
    pub birefnet_gpu: f64,
    pub finish: f64,
    pub preprocess: f64,
    pub real_alpha: bool,
    pub metal_peak: u64,
}

/// Whether `path` names a photo (.png, .jpg, .jpeg or .webp) rather than a
/// safetensors picture.
///
/// Upstream: `photo.zig:11  pub fn isPhoto`.
#[must_use]
pub fn is_photo(path: &str) -> bool {
    let Some(ext) = Path::new(path).extension().and_then(|e| e.to_str()) else {
        return false;
    };
    [".png", ".jpg", ".jpeg", ".webp"]
        .iter()
        .any(|e| ext.eq_ignore_ascii_case(&e[1..]))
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
    // `std.hash.Crc32` over kind then body
    out.extend_from_slice(&crc32(&full).to_be_bytes());
}

/// An 8-bit RGB PNG of `rgb` [h, w, 3], its image data in stored
/// (uncompressed) deflate blocks.
///
/// Upstream: `photo.zig:50  pub fn png`.
///
/// # Panics
/// When `rgb.len() != w * h * 3`.
#[must_use]
pub fn png(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
    assert_eq!(rgb.len(), w * h * 3);
    let mut raw = Vec::with_capacity(h * (1 + w * 3));
    for y in 0..h {
        raw.push(0);
        raw.extend_from_slice(&rgb[y * w * 3..][..w * 3]);
    }
    let mut z = Vec::new();
    z.extend_from_slice(&[0x78, 0x01]);
    let mut at: usize = 0;
    loop {
        let n = (raw.len() - at).min(65535);
        let last = at + n == raw.len();
        z.push(u8::from(last));
        let len = n as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(&raw[at..][..n]);
        at += n;
        if last {
            break;
        }
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut hdr = [0u8; 13];
    hdr[0..4].copy_from_slice(&(w as u32).to_be_bytes());
    hdr[4..8].copy_from_slice(&(h as u32).to_be_bytes());
    hdr[8..13].copy_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &hdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", b"");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors photo.zig:102: the PNG writer's picture decodes back to its
    /// bytes.
    #[test]
    fn the_png_writers_picture_decodes_back_to_its_bytes() {
        let w = 300;
        let h = 90;
        let mut rgb = vec![0u8; w * h * 3];
        for (i, v) in rgb.iter_mut().enumerate() {
            *v = (i * 7) as u8;
        }
        let bytes = png(&rgb, w, h);
        let s = tensorfold_core::picture_png::decode(&bytes).expect("written PNG decodes");
        assert_eq!(w, s.width);
        for i in 0..w * h {
            assert_eq!(&rgb[i * 3..][..3], &s.data[i * s.channels..][..3]);
        }
    }

    /// Mirrors photo.zig:117: a photo is named by its extension, any case.
    #[test]
    fn a_photo_is_named_by_its_extension_any_case() {
        assert!(
            is_photo("a/b.PNG")
                && is_photo("x.jpeg")
                && is_photo("y.webp")
                && is_photo("z.JpG")
        );
        assert!(!is_photo("case/vae.safetensors") && !is_photo("-"));
    }
}
