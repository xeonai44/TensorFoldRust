//! An 8-bit RGB picture as a PNG: one IDAT of zlib-compressed rows, each
//! with filter 0 (none).
//!
//! Port of `zig/src/families/moss_image/png.zig` (54 lines).

use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::Write;

/// The picture's refusals (upstream's `error.PictureSize`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PictureSize;

impl std::fmt::Display for PictureSize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PictureSize")
    }
}

impl std::error::Error for PictureSize {}

/// The CRC-32 of the PNG chunks (the zlib polynomial).
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for b in bytes {
        crc ^= u32::from(*b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// One length, kind, data and CRC chunk (png.zig:32 chunk).
fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut sum = Vec::from(&kind[..]);
    sum.extend_from_slice(data);
    out.extend_from_slice(&crc32(&sum).to_be_bytes());
}

/// The PNG of `rgb` `[height, width, 3]` (png.zig:6 encode).
///
/// # Errors
/// [`PictureSize`] for an empty picture, a size past the header's u31, or a
/// byte count that is not width x height x 3.
pub fn encode(rgb: &[u8], width: usize, height: usize) -> Result<Vec<u8>, PictureSize> {
    if width == 0 || height == 0 || rgb.len() != width * height * 3 {
        return Err(PictureSize);
    }
    if width > i32::MAX as usize || height > i32::MAX as usize {
        return Err(PictureSize);
    }
    let mut z = ZlibEncoder::new(Vec::new(), Compression::default());
    let row = width * 3;
    for y in 0..height {
        z.write_all(&[0]).expect("a vector sink");
        z.write_all(&rgb[y * row..][..row]).expect("a vector sink");
    }
    let compressed = z.finish().expect("a vector sink");
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut header = [0u8; 13];
    header[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    header[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    header[8..13].copy_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &compressed);
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::ZlibDecoder;
    use std::io::Read;

    /// The width, height and RGB rows of a filter-0 8-bit PNG, checking every
    /// chunk's CRC.
    fn decode(png: &[u8]) -> (usize, usize, Vec<u8>) {
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let mut at = 8usize;
        let (mut width, mut height) = (0usize, 0usize);
        let mut idat = Vec::new();
        loop {
            let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
            let kind: [u8; 4] = png[at + 4..at + 8].try_into().unwrap();
            let data = &png[at + 8..at + 8 + len];
            let mut sum = Vec::from(&kind[..]);
            sum.extend_from_slice(data);
            let got = u32::from_be_bytes(png[at + 8 + len..at + 12 + len].try_into().unwrap());
            assert_eq!(crc32(&sum), got, "chunk CRC");
            match &kind {
                b"IHDR" => {
                    width = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
                    height = u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize;
                    assert_eq!(&data[8..13], &[8, 2, 0, 0, 0]);
                }
                b"IDAT" => idat.extend_from_slice(data),
                b"IEND" => break,
                _ => {}
            }
            at += 12 + len;
        }
        let mut raw = Vec::new();
        ZlibDecoder::new(&idat[..]).read_to_end(&mut raw).unwrap();
        let row = width * 3;
        let mut pixels = Vec::new();
        for y in 0..height {
            assert_eq!(raw[y * (row + 1)], 0, "filter none");
            pixels.extend_from_slice(&raw[y * (row + 1) + 1..][..row]);
        }
        (width, height, pixels)
    }

    /// Upstream's walk (png.zig:42): a PNG of a small picture decodes back
    /// to its pixels.
    #[test]
    fn the_png_decodes_back_to_its_pixels() {
        let rgb: Vec<u8> = (0..5 * 3 * 3).map(|i| (i * 37) as u8).collect();
        let png = encode(&rgb, 5, 3).unwrap();
        let (w, h, data) = decode(&png);
        assert_eq!((w, h), (5, 3));
        for i in 0..15 {
            assert_eq!(&rgb[i * 3..][..3], &data[i * 3..][..3]);
        }
        assert_eq!(encode(&rgb[..10], 5, 3), Err(PictureSize));
    }
}
