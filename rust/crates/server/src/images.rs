//! Image input helpers: data URLs, byte limits, format sniffing and the
//! refusal wording.
//!
//! Port of `zig/src/server/images.zig` (552 lines). The pure URL/byte/format
//! helpers and `ByteLimits` are ported; the prompt expansion (`expand`,
//! `expandWith`) depends on the paged `model_text.Text` rendered spans and the
//! engine vision `prepare` callback wiring that the port's server/engine seam
//! has not joined yet (tracked gap: vision image input route).

use crate::errors::Refused;
use serde_json::Value;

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

/// The network fetcher seam for --vision-urls: an https URL's bytes.
/// Upstream: `images.Fetch` (images.zig:54), with the server's HTTP stack
/// injected as a closure.
pub type Fetch<'a> = &'a dyn Fn(&str) -> Result<Vec<u8>, String>;

/// The prompt with image placeholders expanded to tokens, its images and
/// cache ids.
///
/// Upstream: `images.zig:24  pub const Expanded`.
pub struct Expanded {
    pub ids: Vec<u32>,
    pub history_len: usize,
    pub images: Vec<tensorfold_engine::Image<'static>>,
    pub cache_key: Vec<u32>,
    pub frames: Vec<Option<tensorfold_engine::vision::Size>>,
}

/// The image and video parts of normalized `messages`, in the order the
/// template meets them. Upstream: `images.zig:50  fn parts` (video parts are
/// refused by messages normalization and skipped here).
struct Part {
    url: String,
    low: bool,
}

fn parts(messages: &[Value], image_type: &str) -> Vec<Part> {
    let mut out = Vec::new();
    for m in messages {
        let Some(content) = m.get("content").and_then(Value::as_array) else {
            continue;
        };
        for p in content {
            let Some(kind) = p.get("type").and_then(Value::as_str) else {
                continue;
            };
            if kind == "image_url" || kind == image_type {
                let Some(iu) = p.get("image_url") else { continue };
                let url = match iu {
                    Value::String(s) => s.clone(),
                    _ => match iu.get("url").and_then(Value::as_str) {
                        Some(u) => u.to_string(),
                        None => continue,
                    },
                };
                let low = iu
                    .get("detail")
                    .and_then(Value::as_str)
                    .is_some_and(|d| d == "low");
                out.push(Part { url, low });
            }
        }
    }
    out
}

/// An image part's bytes within `limits`, `used` already taken: a data
/// URL's, or with --vision-urls an HTTPS URL's.
///
/// Upstream: `images.zig:71  pub fn sourceBytes`.
pub fn source_bytes(
    fetch: Option<Fetch<'_>>,
    url: &str,
    limits: ByteLimits,
    used: usize,
) -> Result<Vec<u8>, Refused> {
    let limit = limits.each.min(limits.total.saturating_sub(used));
    if url
        .get(..5)
        .is_some_and(|p| p.eq_ignore_ascii_case("data:"))
    {
        if limits.is_chat() {
            let bytes = data_bytes(url)?;
            if bytes.len() > limit {
                return Err(Refused::request("the request's images exceed 20 MB encoded"));
            }
            return Ok(bytes);
        }
        return match data_bytes_of(url, limit, "image") {
            Ok(bytes) => Ok(bytes),
            Err(e) => {
                if e.message.ends_with("the encoded byte limit") {
                    Err(Refused::request(format!(
                        "{} of {}",
                        e.message,
                        megabytes(limit)
                    )))
                } else {
                    Err(e)
                }
            }
        };
    }
    if !url.starts_with("https://") {
        return Err(Refused::request(
            "images require data URLs or public HTTPS URLs",
        ));
    }
    let Some(f) = fetch else {
        return Err(Refused::request(
            "image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls",
        ));
    };
    if url.len() > 2048 {
        return Err(Refused::request("image URL is too long"));
    }
    let bytes = f(url).map_err(Refused::request)?;
    if bytes.is_empty() {
        return Err(Refused::request(
            "image is empty or exceeds the encoded byte limit",
        ));
    }
    Ok(bytes)
}

/// Port-added: cache words locate image rows; the exact mix is this port's
/// deterministic splitmix stand-in for upstream's Wyhash (cache words are
/// in-process hints, and the core also compares each image's full identity).
fn mix_word(mut z: u64) -> u32 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    0x8000_0000 | (z as u32 & 0x7fff_ffff)
}

fn key_open(hash: u64) -> u32 {
    0x8000_0000 | (hash as u32 & 0x7fff_ffff)
}

fn key_close(hash: u64) -> u32 {
    0x8000_0000 | ((hash >> 31) as u32 & 0x7fff_ffff)
}

fn key_row(hash: u64, j: usize) -> u32 {
    mix_word(hash ^ (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

fn is_marker(v: &dyn tensorfold_engine::Vision, t: u32) -> bool {
    t != v.image_token() && v.markers().contains(&t)
}

fn refusal(
    vision: &dyn tensorfold_engine::Vision,
    i: usize,
    err: &tensorfold_engine::vision::PrepareError,
) -> Refused {
    if let Some(words) = vision.explain(err) {
        return Refused::request(format!("image {}: {words}", i + 1));
    }
    Refused::request(format!(
        "image {} could not be decoded; send PNG, JPEG or WebP",
        i + 1
    ))
}

/// The prompt with image placeholders expanded to tokens, its images and
/// cache ids.
///
/// Upstream: `images.zig:176  pub fn expand` (image half) and
/// `images.zig:181  pub fn expandWith`.
pub fn expand_with(
    vision: Option<&dyn tensorfold_engine::Vision>,
    fetch: Option<Fetch<'_>>,
    messages: &[Value],
    ids: &[u32],
    history_len: usize,
    limits: ByteLimits,
) -> Result<Option<Expanded>, Refused> {
    use tensorfold_engine::vision::ImageShare;
    let Some(v) = vision else { return Ok(None) };
    let image_type = v.part_type();
    let ps = parts(messages, image_type);
    let n_images = ps.len();
    let token = v.image_token();
    let marks = ids.iter().filter(|&&t| t == token).count();
    if marks == 0 && n_images > 0 {
        return Err(Refused::server(format!(
            "the chat template wrote no image placeholder for {n_images} image part{}; a template that turns media parts into text has no image path: serve with --chat-template naming one that writes the image token",
            if n_images == 1 { "" } else { "s" }
        )));
    }
    if marks != n_images {
        return Err(Refused::server(format!(
            "the chat template wrote {marks} image placeholders for {n_images} image parts"
        )));
    }
    if ps.is_empty() {
        return Ok(None);
    }
    if n_images > v.max_images() as usize {
        return Err(Refused::request(format!(
            "a request may hold at most {} images (--vision-max-images); it has {n_images}",
            v.max_images()
        )));
    }
    let budget: u32 = match v.image_share() {
        ImageShare::Request => v.image_tokens() / n_images as u32,
        ImageShare::Fixed => v.image_tokens() / v.max_images().max(1),
    };
    if budget < 1 {
        return Err(match v.image_share() {
            ImageShare::Request => {
                Refused::request("the image count exceeds the visual-token budget")
            }
            ImageShare::Fixed => Refused::request(format!(
                "image 1: the visual-token budget (--vision-image-tokens {}) leaves no share for {} images (--vision-max-images)",
                v.image_tokens(),
                v.max_images()
            )),
        });
    }
    let mut prepared = Vec::with_capacity(n_images);
    let mut frames = Vec::with_capacity(n_images);
    let mut bytes_total = 0usize;
    for (i, p) in ps.iter().enumerate() {
        let bytes = source_bytes(fetch, &p.url, limits, bytes_total)?;
        bytes_total += bytes.len();
        match sniff(&bytes) {
            Format::Png | Format::Jpeg | Format::Webp => {}
            Format::Gif | Format::Other => {
                return Err(Refused::request(format!(
                    "image {} is not PNG, JPEG or WebP; send one of those",
                    i + 1
                )));
            }
        }
        let cap = if p.low {
            budget.min(LOW_DETAIL_TOKENS)
        } else {
            budget
        };
        let img = v
            .prepare(&bytes, cap)
            .map_err(|e| refusal(v, i, &e))?;
        if img.tokens == 0 || img.tokens > cap {
            return Err(Refused::request(
                "the image processor exceeded the per-image visual-token budget",
            ));
        }
        frames.push(img.frame);
        prepared.push(img);
    }
    let mut out_ids: Vec<u32> = Vec::new();
    let mut key: Vec<u32> = Vec::new();
    let mut imgs: Vec<tensorfold_engine::Image<'static>> = Vec::new();
    let mut hist = history_len;
    let mut k = 0usize;
    let mut close: Option<u32> = None;
    let wrap = v.wrap();
    for (src, &t) in ids.iter().enumerate() {
        let before = out_ids.len();
        let after = close;
        close = None;
        if t == token && k < prepared.len() {
            let img = &mut prepared[k];
            k += 1;
            let hash = img.hash;
            if !img.pieces.is_empty() {
                let first = key.len();
                let mut j = 0usize;
                for pc in img.pieces.iter_mut() {
                    for &w in &pc.before {
                        both(&mut out_ids, &mut key, w);
                    }
                    let pixels: &'static [f32] =
                        Box::leak(std::mem::take(&mut pc.pixels).into_boxed_slice());
                    imgs.push(tensorfold_engine::Image {
                        pixels,
                        gh: pc.gh,
                        gw: pc.gw,
                        at: out_ids.len() as u32,
                        tokens: pc.tokens,
                        content_size: None,
                        hash: 0,
                    });
                    for _ in 0..pc.tokens {
                        out_ids.push(token);
                        key.push(key_row(hash, j));
                        j += 1;
                    }
                    for &w in &pc.after {
                        both(&mut out_ids, &mut key, w);
                    }
                }
                if first < key.len() {
                    key[first] = key_open(hash);
                    let last = key.len() - 1;
                    key[last] = key_close(hash);
                }
            } else {
                let named = wrap.is_some()
                    || (src > 0 && is_marker(v, ids[src - 1]));
                if let Some(w) = wrap {
                    both(&mut out_ids, &mut key, w[0]);
                }
                if named && !key.is_empty() {
                    let last = key.len() - 1;
                    key[last] = key_open(hash);
                }
                let pixels: &'static [f32] =
                    Box::leak(std::mem::take(&mut img.pixels).into_boxed_slice());
                imgs.push(tensorfold_engine::Image {
                    pixels,
                    gh: img.gh,
                    gw: img.gw,
                    at: out_ids.len() as u32,
                    tokens: img.tokens,
                    content_size: img.content_size,
                    hash: img.hash,
                });
                for j in 0..img.tokens as usize {
                    out_ids.push(token);
                    key.push(key_row(hash, j));
                }
                if let Some(w) = wrap {
                    both(&mut out_ids, &mut key, w[1]);
                    key.push(key_close(hash));
                } else {
                    close = Some(key_close(hash));
                }
            }
        } else {
            out_ids.push(t);
            key.push(match after {
                Some(close_word) if is_marker(v, t) => close_word,
                _ => t,
            });
        }
        if src < history_len {
            hist += out_ids.len().saturating_sub(before + 1);
        }
    }
    Ok(Some(Expanded {
        ids: out_ids,
        history_len: hist,
        images: imgs,
        cache_key: key,
        frames,
    }))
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
