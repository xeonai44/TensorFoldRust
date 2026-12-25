//! A page image's pixel size from its header alone: PNG IHDR, a JPEG frame
//! header, WebP VP8X, VP8 or VP8L.
//!
//! Port of `zig/src/server/ocr/size.zig` (31 lines).

/// The width and height the header names, or None when it names none (or a
/// zero side).
///
/// Upstream: `size.zig:6  pub fn of`.
pub fn of(bytes: &[u8]) -> Option<[u32; 2]> {
    let wh = png(bytes).or_else(|| crate::pdf::jpeg_size(bytes)).or_else(|| webp(bytes))?;
    if wh[0] > 0 && wh[1] > 0 { Some(wh) } else { None }
}

fn png(b: &[u8]) -> Option<[u32; 2]> {
    if b.len() < 24 || !b.starts_with(b"\x89PNG\r\n\x1a\n") || &b[12..16] != b"IHDR" {
        return None;
    }
    Some([
        u32::from_be_bytes([b[16], b[17], b[18], b[19]]),
        u32::from_be_bytes([b[20], b[21], b[22], b[23]]),
    ])
}

fn le24(b: &[u8]) -> u32 {
    u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16)
}

fn webp(b: &[u8]) -> Option<[u32; 2]> {
    if b.len() < 30 || &b[0..4] != b"RIFF" || &b[8..12] != b"WEBP" {
        return None;
    }
    let chunk = &b[12..16];
    if chunk == b"VP8X" {
        // canvas width and height less one, 24-bit little-endian
        return Some([1 + le24(&b[24..27]), 1 + le24(&b[27..30])]);
    }
    if chunk == b"VP8 " {
        // a key frame: 3-byte tag, start code 9d 01 2a, then 14-bit sides
        if &b[23..26] != b"\x9d\x01\x2a" {
            return None;
        }
        let w = u32::from(u16::from_le_bytes([b[26], b[27]])) & 0x3fff;
        let h = u32::from(u16::from_le_bytes([b[28], b[29]])) & 0x3fff;
        return Some([w, h]);
    }
    if chunk == b"VP8L" {
        // signature 0x2f, then 14-bit sides less one
        if b[20] != 0x2f {
            return None;
        }
        let bits = u32::from_le_bytes([b[21], b[22], b[23], b[24]]);
        return Some([(bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1]);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A RIFF WEBP file of one chunk: its four-character code, then `data`
    /// (padded to 18 bytes).
    fn webp(code: &[u8; 4], data: &[u8]) -> [u8; 30] {
        let mut b = [0u8; 30];
        b[0..4].copy_from_slice(b"RIFF");
        b[8..12].copy_from_slice(b"WEBP");
        b[12..16].copy_from_slice(code);
        b[20..20 + data.len()].copy_from_slice(data);
        b
    }

    #[test]
    fn each_header_form_names_its_width_and_height_others_and_zero_sides_name_none() {
        // upstream size_test.zig:18
        let png = crate::ocr::test_support::png(300, 7);
        assert_eq!(of(&png), Some([300, 7]));
        // SOI, then a baseline frame header: length 17, precision 8, height
        // 0x0102, width 0x0304
        let jpeg = b"\xff\xd8\xff\xc0\x00\x11\x08\x01\x02\x03\x04\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01";
        assert_eq!(of(jpeg), Some([0x0304, 0x0102]));
        // VP8X: flags and reserved bytes, then width - 1 and height - 1 as
        // 24-bit little-endian
        assert_eq!(
            of(&webp(b"VP8X", &[0, 0, 0, 0, 0x7f, 0x02, 0x00, 0x6f, 0x11, 0x01])),
            Some([640, 70000])
        );
        // VP8: frame tag, start code, then 14-bit sides (the top two bits are
        // scale)
        assert_eq!(
            of(&webp(b"VP8 ", &[0, 0, 0, 0x9d, 0x01, 0x2a, 0x90, 0x41, 0x2c, 0x01])),
            Some([400, 300])
        );
        // VP8L: signature, then (width - 1) | (height - 1) << 14 in 28 bits
        let bits: u32 = (100 - 1) | ((50 - 1) << 14);
        let mut l = [0u8; 5];
        l[0] = 0x2f;
        l[1..5].copy_from_slice(&bits.to_le_bytes());
        assert_eq!(of(&webp(b"VP8L", &l)), Some([100, 50]));
        assert_eq!(
            of(&webp(b"VP8 ", &[0, 0, 0, 1, 2, 3, 0x90, 0x01, 0x2c, 0x01])),
            None
        );
        assert_eq!(of(&webp(b"ALPH", &[])), None);
        assert_eq!(
            of(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00\x00\x00\x00\x00\x00\x01"),
            None
        );
        assert_eq!(of(b"\x89PNG\r\n\x1a\n"), None);
        assert_eq!(of(b"GIF89a......"), None);
    }
}
