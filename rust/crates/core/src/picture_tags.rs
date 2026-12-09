//! A picture's orientation tag as Pillow's getexif read it: EXIF IFD0's
//! Orientation (0x0112), else XMP's.
//!
//! Port of `zig/src/core/picture/tags.zig` (124 lines).

/// The Orientation tag id.
const ORIENTATION_TAG: u16 = 0x0112;

/// What an unreadable EXIF block did in 0.6.6: refused the picture, or
/// (read first by a JPEG's open) nothing (upstream tags.zig:8 Failure).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    Refuse,
    Ignore,
}

/// The block's refusal (upstream's `error.Invalid`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Invalid;

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Invalid")
    }
}

impl std::error::Error for Invalid {}

/// The byte order of a TIFF block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endian {
    Big,
    Little,
}

fn read_u16(b: &[u8], e: Endian) -> u16 {
    let x: [u8; 2] = b[..2].try_into().expect("2 bytes");
    match e {
        Endian::Big => u16::from_be_bytes(x),
        Endian::Little => u16::from_le_bytes(x),
    }
}

fn read_i16(b: &[u8], e: Endian) -> i16 {
    let x: [u8; 2] = b[..2].try_into().expect("2 bytes");
    match e {
        Endian::Big => i16::from_be_bytes(x),
        Endian::Little => i16::from_le_bytes(x),
    }
}

fn read_u32(b: &[u8], e: Endian) -> u32 {
    let x: [u8; 4] = b[..4].try_into().expect("4 bytes");
    match e {
        Endian::Big => u32::from_be_bytes(x),
        Endian::Little => u32::from_le_bytes(x),
    }
}

fn read_i32(b: &[u8], e: Endian) -> i32 {
    let x: [u8; 4] = b[..4].try_into().expect("4 bytes");
    match e {
        Endian::Big => i32::from_be_bytes(x),
        Endian::Little => i32::from_le_bytes(x),
    }
}

fn read_u64(b: &[u8], e: Endian) -> u64 {
    let x: [u8; 8] = b[..8].try_into().expect("8 bytes");
    match e {
        Endian::Big => u64::from_be_bytes(x),
        Endian::Little => u64::from_le_bytes(x),
    }
}

fn read_i64(b: &[u8], e: Endian) -> i64 {
    let x: [u8; 8] = b[..8].try_into().expect("8 bytes");
    match e {
        Endian::Big => i64::from_be_bytes(x),
        Endian::Little => i64::from_le_bytes(x),
    }
}

/// The orientation (only 2-8 turn the picture), or Invalid where Pillow
/// raised (upstream tags.zig:11 orientation).
pub fn orientation(
    exif: Option<&[u8]>,
    xmp: Option<&[u8]>,
    failure: Failure,
) -> Result<u32, Invalid> {
    if let Some(block) = exif {
        match from_exif(block) {
            Err(e) => {
                return if failure == Failure::Ignore { Ok(1) } else { Err(e) };
            }
            Ok(Some(o)) => return Ok(o),
            Ok(None) => {}
        }
    }
    Ok(match xmp {
        Some(x) => from_xmp(x).unwrap_or(1),
        None => 1,
    })
}

/// The found tag's type and bytes.
struct Entry<'a> {
    kind: u16,
    value: &'a [u8],
}

impl Entry<'_> {
    /// The first value as Pillow compared it with the transposes' keys; 0
    /// when it equals none (upstream tags.zig:60 number).
    fn number(&self, endian: Endian) -> u32 {
        let v = self.value;
        let x: f64 = match self.kind {
            3 => read_u16(v, endian) as f64,
            4 | 13 => read_u32(v, endian) as f64,
            6 => (v[0] as i8) as f64,
            8 => read_i16(v, endian) as f64,
            9 => read_i32(v, endian) as f64,
            5 => ratio(
                read_u32(v, endian) as f64,
                read_u32(&v[4..], endian) as f64,
            ),
            10 => ratio(
                read_i32(v, endian) as f64,
                read_i32(&v[4..], endian) as f64,
            ),
            11 => f32::from_bits(read_u32(v, endian)) as f64,
            12 => f64::from_bits(read_u64(v, endian)),
            16 | 18 => read_u64(v, endian) as f64,
            17 => read_i64(v, endian) as f64,
            // bytes and text: a value no transpose key equals
            _ => 0.0,
        };
        if (2.0..=8.0).contains(&x) && x == x.trunc() {
            x as u32
        } else {
            0
        }
    }
}

/// IFD0's Orientation, its first value as a number; None when absent
/// (upstream tags.zig:20 fromExif).
fn from_exif(block: &[u8]) -> Result<Option<u32>, Invalid> {
    let mut tiff = block;
    while tiff.starts_with(b"Exif\x00\x00") {
        tiff = &tiff[6..];
    }
    if tiff.is_empty() {
        return Ok(None);
    }
    if tiff.len() < 8 {
        return Err(Invalid);
    }
    let head = &tiff[..4];
    let endian = if head == b"MM\x00\x2a" || head == b"MM\x2a\x00" {
        Endian::Big
    } else if head == b"II\x2a\x00" || head == b"II\x00\x2a" {
        Endian::Little
    } else {
        // a BigTIFF header too: 0.6.6 failed reading its 8-byte offset
        return Err(Invalid);
    };
    let mut found: Option<Entry<'_>> = None;
    let ifd = read_u32(&tiff[4..8], endian) as usize;
    if ifd > tiff.len() || tiff.len() - ifd < 2 {
        return Ok(None);
    }
    let count = read_u16(&tiff[ifd..], endian);
    for i in 0..count as usize {
        let at = ifd + 2 + 12 * i;
        // Pillow stopped reading the directory there and kept the tags before
        if at + 12 > tiff.len() {
            break;
        }
        let e = &tiff[at..][..12];
        let kind = read_u16(&e[2..], endian);
        let n = read_u32(&e[4..], endian);
        let Some(unit) = unit_size(kind) else {
            continue;
        };
        let size = n as u64 * unit;
        let value: &[u8] = if size <= 4 {
            &e[8..][..size as usize]
        } else {
            let off = read_u32(&e[8..], endian) as usize;
            // a short read ended Pillow's directory
            if off > tiff.len() || tiff.len() - off < size as usize {
                break;
            }
            &tiff[off..][..size as usize]
        };
        if value.is_empty() {
            continue;
        }
        if read_u16(e, endian) == ORIENTATION_TAG {
            found = Some(Entry { kind, value });
        }
    }
    Ok(found.map(|e| e.number(endian)))
}

/// A rational's value; Pillow's zero denominator equals no key
/// (upstream tags.zig:81 ratio).
fn ratio(num: f64, den: f64) -> f64 {
    if den == 0.0 {
        0.0
    } else {
        num / den
    }
}

/// The bytes a value of a TIFF type takes, for the types Pillow loads
/// (upstream tags.zig:86 unitSize).
fn unit_size(kind: u16) -> Option<u64> {
    match kind {
        1 | 2 | 6 | 7 => Some(1),
        3 | 8 => Some(2),
        4 | 9 | 11 | 13 => Some(4),
        5 | 10 | 12 | 16 | 17 | 18 => Some(8),
        _ => None,
    }
}

/// XMP's first `tiff:Orientation="D` or `tiff:Orientation>D`, D one digit
/// (upstream tags.zig:97 fromXmp).
fn from_xmp(xmp: &[u8]) -> Option<u32> {
    let key = b"tiff:Orientation";
    let mut from: usize = 0;
    while let Some(rel) = xmp[from..].windows(key.len()).position(|w| w == key) {
        let at = from + rel;
        let rest = &xmp[at + key.len()..];
        let quoted = rest.len() >= 2 && rest[0] == b'=' && rest[1] == b'"';
        if !quoted && !rest.starts_with(b">") {
            from = at + 1;
            continue;
        }
        let digit = &rest[if quoted { 2 } else { 1 }..];
        if !digit.is_empty() && digit[0].is_ascii_digit() {
            return Some((digit[0] - b'0') as u32);
        }
        from = at + 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orientation_from_exif_either_byte_order_and_xmp_only_without_the_exif_tag() {
        // upstream tags.zig:110's test
        let le = b"Exif\x00\x00II\x2a\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\x01\x00\x00\x00\x06\x00\x00\x00";
        let be = b"MM\x00\x2a\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00\x08\x00\x00";
        assert_eq!(orientation(Some(le), None, Failure::Refuse), Ok(6));
        assert_eq!(
            orientation(Some(be), Some(br#"<x tiff:Orientation="3"/>"#), Failure::Refuse),
            Ok(8)
        );
        assert_eq!(
            orientation(None, Some(b"<tiff:Orientation>3</tiff:Orientation>"), Failure::Refuse),
            Ok(3)
        );
        assert_eq!(
            orientation(None, Some(br#"tiff:Orientation tiff:Orientation="7""#), Failure::Refuse),
            Ok(7)
        );
        assert_eq!(orientation(None, Some(b"tiff:Orientation=7"), Failure::Refuse), Ok(1));
        let bad = b"Exif\x00\x00XX\x2a\x00\x08\x00\x00\x00";
        assert_eq!(orientation(Some(bad), None, Failure::Refuse), Err(Invalid));
        assert_eq!(
            orientation(Some(bad), Some(br#"tiff:Orientation="6""#), Failure::Ignore),
            Ok(1)
        );
        // a BYTE-typed tag is present, so XMP is not read, and Pillow's
        // bytes value turned nothing
        let byte = b"II\x2a\x00\x08\x00\x00\x00\x01\x00\x12\x01\x01\x00\x01\x00\x00\x00\x06\x00\x00\x00";
        assert_eq!(orientation(Some(byte), Some(br#"tiff:Orientation="6""#), Failure::Refuse), Ok(0));
    }
}
