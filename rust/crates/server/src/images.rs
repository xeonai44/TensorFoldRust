//! Image input helpers: data URLs, byte limits, format sniffing and the
//! refusal wording.
//!
//! Port of `zig/src/server/images.zig` (552 lines). The pure URL/byte/format
//! helpers and `ByteLimits` are ported; the prompt expansion (`expand`,
//! `expandWith`) depends on the paged `model_text.Text` rendered spans and the
//! engine vision `prepare` callback wiring that the port's server/engine seam
//! has not joined yet (tracked gap: vision image input route).

use crate::errors::Refused;

/// `images.py`'s limits: an image's and a request's encoded bytes, and the
/// visual tokens of a low-detail image.
///
/// Upstream: `max_image_bytes`, `max_request_bytes`, `low_detail_tokens`
/// (images.zig:11).
pub const MAX_IMAGE_BYTES: usize = 10 << 20;
pub const MAX_REQUEST_BYTES: usize = 20 << 20;
pub const LOW_DETAIL_TOKENS: u32 = 256;

/// A request's encoded image bytes: each image's and all of them together;
/// the defaults are chat's.
///
/// Upstream: `ByteLimits` (images.zig:15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteLimits {
    pub each: usize,
    pub total: usize,
}

impl Default for ByteLimits {
    fn default() -> ByteLimits {
        ByteLimits {
            each: MAX_IMAGE_BYTES,
            total: MAX_REQUEST_BYTES,
        }
    }
}

impl ByteLimits {
    /// Chat's own limits, whose refusals keep images.py's words; a route with
    /// its own limits gets refusals naming them.
    ///
    /// Upstream: `isChat` (images.zig:20).
    pub fn is_chat(self) -> bool {
        self.each == MAX_IMAGE_BYTES && self.total == MAX_REQUEST_BYTES
    }
}

/// `bytes` as the refusals name it: "10 MB", "10.5 MB" for a part of one, or
/// "2 bytes" below a tenth of one.
///
/// Upstream: `megabytes` (images.zig:34).
pub fn megabytes(bytes: usize) -> String {
    let mb = 1usize << 20;
    if bytes % mb == 0 {
        format!("{} MB", bytes / mb)
    } else if bytes < mb / 10 {
        format!("{bytes} bytes")
    } else {
        format!("{:.1} MB", bytes as f64 / mb as f64)
    }
}

/// The image's format from its first bytes, before any decoder sees it.
///
/// Upstream: `Format`/`sniff` (images.zig:143).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Png,
    Jpeg,
    Gif,
    Webp,
    Other,
}

/// Upstream: `sniff` (images.zig:146).
pub fn sniff(bytes: &[u8]) -> Format {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Format::Png
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Format::Jpeg
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Format::Gif
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Format::Webp
    } else {
        Format::Other
    }
}

/// A data URL's bytes (base64 or percent-encoded).
///
/// Upstream: `dataBytes` (images.zig:104).
pub fn data_bytes(url: &str) -> Result<Vec<u8>, Refused> {
    data_bytes_of(url, MAX_IMAGE_BYTES, "image")
}

/// A data URL's bytes, at most `max` of them; `noun` names the medium in the
/// refusals.
///
/// Upstream: `dataBytesOf` (images.zig:109).
pub fn data_bytes_of(url: &str, max: usize, noun: &str) -> Result<Vec<u8>, Refused> {
    if !url
        .get(..5)
        .is_some_and(|p| p.eq_ignore_ascii_case("data:"))
    {
        return Err(Refused::request(format!("invalid {noun} data URL")));
    }
    let Some(comma) = url.find(',') else {
        return Err(Refused::request(format!("invalid {noun} data URL")));
    };
    let header = &url[5..comma];
    let payload = &url[comma + 1..];
    if header.len() > 256 {
        return Err(Refused::request(format!("invalid {noun} data URL")));
    }
    let mut it = header.split(';');
    let _ = it.next();
    let enc = it.next();
    if it.next().is_some() || (enc.is_some() && !enc.unwrap().eq_ignore_ascii_case("base64")) {
        return Err(Refused::request(format!(
            "{noun} data URL supports only optional base64 encoding"
        )));
    }
    if enc.is_some() {
        if payload.len() > 4 * max.div_ceil(3) {
            return Err(Refused::request(format!(
                "{noun} data URL exceeds the encoded byte limit"
            )));
        }
        let out = base64_decode(payload).ok_or_else(|| {
            Refused::request(format!("invalid {noun} data URL encoding"))
        })?;
        if out.is_empty() || out.len() > max {
            return Err(Refused::request(format!(
                "{noun} is empty or exceeds the encoded byte limit"
            )));
        }
        return Ok(out);
    }
    if payload.len() > max.saturating_mul(3) {
        return Err(Refused::request(format!(
            "{noun} data URL exceeds the encoded byte limit"
        )));
    }
    let bytes = payload.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = hex_digit(bytes[i + 1]).ok_or_else(|| {
                Refused::request(format!("invalid {noun} data URL encoding"))
            })?;
            let lo = hex_digit(bytes[i + 2]).ok_or_else(|| {
                Refused::request(format!("invalid {noun} data URL encoding"))
            })?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    if out.is_empty() || out.len() > max {
        return Err(Refused::request(format!(
            "{noun} is empty or exceeds the encoded byte limit"
        )));
    }
    Ok(out)
}

fn hex_digit(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// Standard base64 with padding, strict on characters and length (the Zig
/// standard decoder's shape).
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (chunk_index, chunk) in bytes.chunks(4).enumerate() {
        let last = chunk_index + 1 == bytes.len() / 4;
        let mut vals = [0u8; 4];
        let mut pad = 0usize;
        for (i, &c) in chunk.iter().enumerate() {
            if c == b'=' {
                if !last || i < 2 {
                    return None;
                }
                pad += 1;
                vals[i] = 0;
            } else {
                if pad > 0 {
                    return None;
                }
                let v = match c {
                    b'A'..=b'Z' => c - b'A',
                    b'a'..=b'z' => c - b'a' + 26,
                    b'0'..=b'9' => c - b'0' + 52,
                    b'+' => 62,
                    b'/' => 63,
                    _ => return None,
                };
                vals[i] = v;
            }
        }
        if pad == 1 && vals[2] & 0x3 != 0 {
            return None;
        }
        if pad == 2 && vals[1] & 0xF != 0 {
            return None;
        }
        out.push((vals[0] << 2) | (vals[1] >> 4));
        if pad < 2 {
            out.push((vals[1] << 4) | (vals[2] >> 2));
        }
        if pad < 1 {
            out.push((vals[2] << 6) | vals[3]);
        }
    }
    Some(out)
}

/// Appends a token to the prompt and its cache key alike.
///
/// Upstream: `both` (images.zig:340).
pub fn both(ids: &mut Vec<u32>, key: &mut Vec<u32>, t: u32) {
    ids.push(t);
    key.push(t);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `images.zig:369  test "data URLs decode; remote URLs are
    /// refused"` (the pure data-url half; remote fetch lives with media_fetch).
    #[test]
    fn data_urls_decode_and_bad_ones_are_refused() {
        assert_eq!(data_bytes("data:image/png;base64,aGkh").unwrap(), b"hi!");
        assert_eq!(data_bytes("data:text/plain,a%20b").unwrap(), b"a b");
        assert!(data_bytes("data:image/png;base64,***").is_err());
        assert_eq!(
            megabytes(MAX_IMAGE_BYTES),
            "10 MB"
        );
        assert_eq!(megabytes(2), "2 bytes");
        assert!(ByteLimits::default().is_chat());
        assert!(!ByteLimits { each: 2, total: 32 << 20 }.is_chat());
        // a route's own limits name the limit in use
        let err = data_bytes_of("data:,abc", 2, "image").unwrap_err();
        assert_eq!(err.message, "image is empty or exceeds the encoded byte limit");
    }

    /// Upstream: `images.zig:545  test "formats from their first bytes"`.
    #[test]
    fn formats_from_their_first_bytes() {
        assert_eq!(sniff(b"\x89PNG\r\n\x1a\nrest"), Format::Png);
        assert_eq!(sniff(b"\xff\xd8\xff\xe0"), Format::Jpeg);
        assert_eq!(sniff(b"GIF89a..."), Format::Gif);
        assert_eq!(sniff(b"RIFF\x10\x00\x00\x00WEBPVP8 "), Format::Webp);
        assert_eq!(sniff(b"\x00\x00\x00\x18ftypheic"), Format::Other);
    }

    /// Port-added: both appends to prompt and cache key alike.
    #[test]
    fn both_appends_to_both_lists() {
        let (mut ids, mut key) = (vec![1], vec![1]);
        both(&mut ids, &mut key, 9);
        assert_eq!(ids, vec![1, 9]);
        assert_eq!(key, vec![1, 9]);
    }
}
