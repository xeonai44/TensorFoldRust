//! Image input helpers: data URLs, byte limits, format sniffing and the
//! refusal wording.
//!
//! Port of `zig/src/server/images.zig` (552 lines): the URL/byte/format
//! helpers, `ByteLimits`, the `--vision-urls` fetch seam, and the prompt
//! expansion (`expand`/`expandWith`) over the engine's `Vision` trait. The
//! expansion's images own their pixels (Rust's safe self-reference), ready to
//! borrow into the engine's `Image` rows. The network transport behind the
//! fetch seam is the host's (no TLS client dependency in this crate).

use crate::errors::Refused;
use crate::image_key;
use crate::media_fetch;
use crate::videos;
use crate::Text;
use serde_json::Value;
use tensorfold_engine::vision::{PrepareError, Size};
use tensorfold_engine::{PreparedImage, PreparedVideo, Vision};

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
pub(crate) fn base64_decode(text: &str) -> Option<Vec<u8>> {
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


/// One image of an expanded prompt: the engine's `Image` fields with the
/// pixels kept alongside (owned rather than borrowed).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExpandedImage {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub at: u32,
    pub tokens: u32,
    pub content_size: Option<[u32; 2]>,
    pub hash: u64,
}

/// The prompt with image placeholders expanded to tokens and video ones to
/// frame groups, its images and cache ids.
///
/// Upstream: `Expanded` (images.zig:24).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Expanded {
    pub ids: Vec<u32>,
    pub history_len: usize,
    pub images: Vec<ExpandedImage>,
    pub cache_key: Vec<u32>,
    pub frames: Vec<Option<Size>>,
}

/// The fetch seam for `--vision-urls`: a URL's bytes at most `max_bytes` by
/// `deadline` for the accepted media types, or the refusal's words. None
/// stands for a server started without `--vision-urls`.
pub type FetchFn<'a> = &'a dyn Fn(&str, usize, i128, &[&str]) -> Result<Vec<u8>, String>;

pub struct Fetch<'a> {
    pub get: FetchFn<'a>,
}

#[derive(Clone, Debug)]
struct Part {
    video: bool,
    url: String,
    low: bool,
}

/// The image and video parts of normalized `messages`, in the order the
/// template meets them.
///
/// Upstream: `parts` (images.zig:48).
fn parts(messages: &Value, image_type: &str) -> Vec<Part> {
    let mut out = Vec::new();
    let Some(list) = messages.as_array() else {
        return out;
    };
    for m in list {
        let Some(content) = m.get("content").and_then(Value::as_array) else {
            continue;
        };
        for p in content {
            let Some(kind) = p.get("type").and_then(Value::as_str) else {
                continue;
            };
            if kind == "image_url" || kind == image_type {
                let Some(iu) = p.get("image_url") else {
                    continue;
                };
                let Some(url) = iu.get("url").and_then(Value::as_str) else {
                    continue;
                };
                let low = iu
                    .get("detail")
                    .and_then(Value::as_str)
                    .is_some_and(|d| d == "low");
                out.push(Part {
                    video: false,
                    url: url.to_string(),
                    low,
                });
            } else if kind == "video_url" {
                let Some(url) = p
                    .get("video_url")
                    .and_then(|v| v.get("url"))
                    .and_then(Value::as_str)
                else {
                    continue;
                };
                out.push(Part {
                    video: true,
                    url: url.to_string(),
                    low: false,
                });
            }
        }
    }
    out
}

/// An image part's bytes within `limits`, `used` already taken: a data URL's,
/// or with --vision-urls an HTTPS URL's.
///
/// Upstream: `sourceBytes` (images.zig:88).
pub fn source_bytes(
    fetch: Option<&Fetch<'_>>,
    url: &str,
    limits: ByteLimits,
    used: usize,
    deadline: i128,
) -> Result<Vec<u8>, Refused> {
    let limit = limits.each.min(limits.total.saturating_sub(used));
    if url
        .get(..5)
        .is_some_and(|p| p.eq_ignore_ascii_case("data:"))
    {
        if limits.is_chat() {
            // images.py's words: the image's own cap, then the request's 20 MB
            let bytes = data_bytes_of(url, MAX_IMAGE_BYTES, "image")?;
            if bytes.len() > limit {
                return Err(Refused::request(
                    "the request's images exceed 20 MB encoded",
                ));
            }
            return Ok(bytes);
        }
        return data_bytes_of(url, limit, "image").map_err(|e| {
            if !e.message.ends_with("the encoded byte limit") {
                e
            } else {
                Refused::request(format!("{} of {}", e.message, megabytes(limit)))
            }
        });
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
    if url.len() > media_fetch::MAX_URL_CHARS {
        return Err(Refused::request("image URL is too long"));
    }
    let deadline = media_fetch::within(deadline, media_fetch::TIMEOUT_S);
    let bytes = match (f.get)(url, limit, deadline, media_fetch::IMAGE_MEDIA) {
        Ok(bytes) => bytes,
        Err(text) => return Err(Refused::request(text)),
    };
    if bytes.is_empty() {
        return Err(Refused::request(
            "image is empty or exceeds the encoded byte limit",
        ));
    }
    Ok(bytes)
}

/// A prepare error the engine words is refused in the engine's words, others
/// in the server's.
///
/// Upstream: `refusal` (images.zig:155).
fn refusal(v: &dyn Vision, i: usize, each: usize, err: &PrepareError) -> Refused {
    if let Some(words) = v.explain(err) {
        return Refused::request(format!("image {}: {words}", i + 1));
    }
    match err.to_string().as_str() {
        "Oversized" => Refused::request(format!(
            "image {} exceeds the limits: {} encoded, 8192 pixels a side, 16 megapixels",
            i + 1,
            megabytes(each)
        )),
        "Animated" => Refused::request(format!(
            "image {}: animated and multipage images are unsupported; send a single frame",
            i + 1
        )),
        "ImageTooSmall" => Refused::request(format!(
            "image {}: the visual-token budget is too small for an image",
            i + 1
        )),
        _ => Refused::request(format!(
            "image {} could not be decoded; send PNG, JPEG or WebP",
            i + 1
        )),
    }
}

/// A video group's time as text at the end of `ids`; Qwen's "<X.Y seconds>"
/// when `angle`.
///
/// Upstream: `appendTime` (images.zig:300).
fn append_time(
    text: &Text,
    ids: &mut Vec<u32>,
    key: &mut Vec<u32>,
    secs: f64,
    angle: bool,
) {
    let words = videos::seconds(secs);
    let shown = if angle {
        format!("<{words}>")
    } else {
        words
    };
    let time = text.tokenizer.encode(&shown);
    ids.extend_from_slice(&time);
    key.extend_from_slice(&time);
}

/// Appends one image's rows, its engine entry and its cache words; `named`:
/// the word before them is its marker's.
///
/// Upstream: `placeImage` (images.zig:346).
fn place_image(
    ids: &mut Vec<u32>,
    key: &mut Vec<u32>,
    imgs: &mut Vec<ExpandedImage>,
    token: u32,
    img: &PreparedImage,
    named: bool,
) {
    if named {
        if let Some(last) = key.last_mut() {
            *last = image_key::open(img.hash);
        }
    }
    imgs.push(ExpandedImage {
        pixels: img.pixels.clone(),
        gh: img.gh,
        gw: img.gw,
        at: ids.len() as u32,
        tokens: img.tokens,
        content_size: img.content_size,
        hash: img.hash,
    });
    for j in 0..img.tokens as usize {
        ids.push(token);
        key.push(image_key::row(img.hash, j));
    }
}

/// The prompt with image placeholders expanded to tokens and video ones to
/// frame groups, its images and cache ids.
///
/// Upstream: `expand` (images.zig:176).
#[allow(clippy::too_many_arguments)]
pub fn expand(
    vision: Option<&dyn Vision>,
    fetch: Option<&Fetch<'_>>,
    text: &Text,
    messages: &Value,
    ids: &[u32],
    history_len: usize,
) -> Result<Option<Expanded>, Refused> {
    expand_with(
        vision,
        fetch,
        text,
        messages,
        ids,
        history_len,
        ByteLimits::default(),
    )
}

/// `expand` with the request's own encoded-byte limits in place of chat's.
///
/// Upstream: `expandWith` (images.zig:181).
#[allow(clippy::too_many_arguments)]
pub fn expand_with(
    vision: Option<&dyn Vision>,
    fetch: Option<&Fetch<'_>>,
    text: &Text,
    messages: &Value,
    ids: &[u32],
    history_len: usize,
    limits: ByteLimits,
) -> Result<Option<Expanded>, Refused> {
    let Some(v) = vision else {
        return Ok(None);
    };
    let video = v.video();
    let ps = parts(messages, v.part_type());
    let n_images = ps.iter().filter(|p| !p.video).count();
    let n_videos = ps.len() - n_images;
    let video_token: Option<u32> = video.map(|o| o.video_token);
    // the template's placeholders alone, one per part (request text cannot
    // match a marker)
    let mut marks = 0usize;
    let mut video_marks = 0usize;
    for &t in ids {
        if t == v.image_token() {
            marks += 1;
        }
        if video_token == Some(t) {
            video_marks += 1;
        }
    }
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
    if video_marks != n_videos {
        return Err(Refused::server(format!(
            "the chat template wrote {video_marks} video placeholders for {n_videos} video parts"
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
    if let Some(o) = video {
        if n_videos > o.max_videos as usize {
            return Err(Refused::request(format!(
                "a request supports at most {} videos",
                o.max_videos
            )));
        }
    }
    // the tokens one image takes: --vision-image-share request splits by this
    // request's count, fixed by the image limit
    let budget: u32 = if n_images == 0 {
        0
    } else {
        match v.image_share() {
            tensorfold_engine::ImageShare::Request => v.image_tokens() / n_images as u32,
            tensorfold_engine::ImageShare::Fixed => v.image_tokens() / v.max_images(),
        }
    };
    if n_images > 0 && budget < 1 {
        return match v.image_share() {
            tensorfold_engine::ImageShare::Request => Err(Refused::request(
                "the image count exceeds the visual-token budget",
            )),
            tensorfold_engine::ImageShare::Fixed => Err(Refused::request(format!(
                "image 1: the visual-token budget (--vision-image-tokens {}) leaves no share for {} images (--vision-max-images)",
                v.image_tokens(),
                v.max_images()
            ))),
        };
    }
    let mut prepared: Vec<Option<PreparedImage>> = vec![None; n_images];
    let mut frames: Vec<Option<Size>> = vec![None; n_images];
    let mut clips: Vec<Option<PreparedVideo>> = vec![None; n_videos];
    let mut bytes_total: usize = 0;
    let now = crate::clock::now_ns();
    let deadline: i128 = if fetch.is_some() {
        now + i128::from(media_fetch::TOTAL_S) * 1_000_000_000
    } else {
        0
    };
    let mut video_budget = videos::Budget {
        used: 0,
        deadline: if fetch.is_some() {
            now + i128::from(videos::TOTAL_S) * 1_000_000_000
        } else {
            0
        },
    };
    let mut ii = 0usize;
    let mut vi = 0usize;
    for p in &ps {
        if p.video {
            let o = video.expect("placeholders checked the video offer");
            let per_video = o.video_tokens / n_videos as u32;
            clips[vi] = Some(videos::prepare(o, fetch, &p.url, vi, per_video, &mut video_budget)?);
            vi += 1;
            continue;
        }
        let i = ii;
        ii += 1;
        let bytes = source_bytes(fetch, &p.url, limits, bytes_total, deadline)?;
        bytes_total += bytes.len();
        match sniff(&bytes) {
            Format::Png | Format::Jpeg | Format::Webp => {}
            Format::Gif | Format::Other => {
                return Err(Refused::request(format!(
                    "image {} is not PNG, JPEG or WebP; send one of those",
                    i + 1
                )))
            }
        }
        let cap = if p.low {
            budget.min(LOW_DETAIL_TOKENS)
        } else {
            budget
        };
        let img = v
            .prepare(&bytes, cap)
            .map_err(|e| refusal(v, i, limits.each, &e))?;
        if img.tokens == 0 || img.tokens > cap {
            return Err(Refused::request(
                "the image processor exceeded the per-image visual-token budget",
            ));
        }
        frames[i] = img.frame;
        prepared[i] = Some(img);
    }
    let mut out_ids: Vec<u32> = Vec::new();
    let mut key: Vec<u32> = Vec::new();
    let mut imgs: Vec<ExpandedImage> = Vec::new();
    let mut hist = history_len;
    let mut k = 0usize;
    let mut kv = 0usize;
    let mut close: Option<u32> = None;
    for (src, &t) in ids.iter().enumerate() {
        let before = out_ids.len();
        let after = close;
        close = None;
        if t == v.image_token() && prepared.get(k).is_some_and(|p| {
            p.as_ref()
                .is_some_and(|img| !img.pieces.is_empty())
        }) {
            let img = prepared[k].take().expect("an image");
            crate::image_pieces::place(&mut out_ids, &mut key, &mut imgs, t, &img);
            k += 1;
        } else if t == v.image_token() {
            let img = prepared[k].take().expect("an image");
            k += 1;
            if let Some(w) = v.wrap() {
                both(&mut out_ids, &mut key, w[0]);
            }
            let named = v.wrap().is_some()
                || (src > 0 && image_key::is_marker(v, ids[src - 1]));
            place_image(&mut out_ids, &mut key, &mut imgs, t, &img, named);
            if let Some(w) = v.wrap() {
                out_ids.push(w[1]);
                key.push(image_key::close(img.hash));
            } else {
                close = Some(image_key::close(img.hash));
            }
        } else if let Some(o) = video.filter(|o| o.video_token == t) {
            let clip = clips[kv].take().expect("a video clip");
            kv += 1;
            let time_token = o.time_first.unwrap_or(v.image_token());
            let labels_empty = clip.labels.is_empty();
            for (gi, g) in clip.groups.iter().enumerate() {
                let secs = clip.times.get(gi).copied().unwrap_or(0.0);
                if clip.labels.len() > gi {
                    let words = text.tokenizer.encode(&clip.labels[gi]);
                    out_ids.extend_from_slice(&words);
                    key.extend_from_slice(&words);
                }
                if labels_empty && o.time_first.is_some() {
                    append_time(text, &mut out_ids, &mut key, secs, true);
                }
                out_ids.push(o.group_open);
                key.push(o.group_open);
                place_image(&mut out_ids, &mut key, &mut imgs, time_token, g, true);
                out_ids.push(o.group_close);
                key.push(image_key::close(g.hash));
                if !labels_empty {
                    continue;
                }
                if o.time_first.is_none() {
                    append_time(text, &mut out_ids, &mut key, secs, false);
                }
            }
        } else {
            out_ids.push(t);
            let word = match after {
                Some(a) if image_key::is_marker(v, t) => a,
                _ => t,
            };
            key.push(word);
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
    use crate::Text;
    use std::sync::Mutex;
    use tensorfold_engine::{Piece, PreparedImage, VideoOffer};

    struct FakeVision {
        image_token: u32,
        image_tokens: u32,
        max_images: u32,
        share: tensorfold_engine::ImageShare,
        markers: Vec<u32>,
        wrap: Option<[u32; 2]>,
        part_type: &'static str,
        error: Option<&'static str>,
        caps: Mutex<Vec<u32>>,
        video_offer: Option<VideoOffer<'static>>,
    }

    impl Default for FakeVision {
        fn default() -> FakeVision {
            FakeVision {
                image_token: 64, // '<'
                image_tokens: 64,
                max_images: 4,
                share: tensorfold_engine::ImageShare::Request,
                markers: Vec::new(),
                wrap: None,
                part_type: "image_url",
                error: None,
                caps: Mutex::new(Vec::new()),
                video_offer: None,
            }
        }
    }

    impl tensorfold_engine::Vision for FakeVision {
        fn prepare(
            &self,
            bytes: &[u8],
            max_tokens: u32,
        ) -> Result<PreparedImage, tensorfold_engine::vision::PrepareError> {
            self.caps.lock().unwrap().push(max_tokens);
            if let Some(e) = self.error {
                return Err(Box::new(std::io::Error::other(e)));
            }
            let tokens = (bytes.len() as u32).saturating_sub(3).min(max_tokens);
            Ok(PreparedImage {
                pixels: Vec::new(),
                gh: 2,
                gw: 2 * tokens,
                tokens,
                content_size: Some([16, 16]),
                hash: u64::from(*bytes.get(3).unwrap_or(&0)),
                pieces: Vec::new(),
                frame: None,
            })
        }
        fn image_token(&self) -> u32 {
            self.image_token
        }
        fn markers(&self) -> &[u32] {
            &self.markers
        }
        fn part_type(&self) -> &str {
            self.part_type
        }
        fn wrap(&self) -> Option<[u32; 2]> {
            self.wrap
        }
        fn image_tokens(&self) -> u32 {
            self.image_tokens
        }
        fn max_images(&self) -> u32 {
            self.max_images
        }
        fn image_share(&self) -> tensorfold_engine::ImageShare {
            self.share
        }
        fn video(&self) -> Option<&VideoOffer<'_>> {
            self.video_offer.as_ref()
        }
        fn explain(&self, err: &tensorfold_engine::vision::PrepareError) -> Option<&str> {
            (err.to_string() == "NoJpegLibrary").then_some("JPEG images need the decoder library")
        }
    }

    fn test_text(tag: &str) -> Text {
        let dir = std::env::temp_dir().join(format!(
            "tf-images-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), "{{ messages }}").unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        Text::read(
            crate::speech_route::tests::byte_tokenizer(),
            template,
            Vec::new(),
        )
    }

    fn messages(json: &str) -> Value {
        serde_json::from_str(json).expect("messages")
    }

    /// Upstream: `images.zig:369  test "data URLs decode; remote URLs are
    /// refused"` — sourceBytes half.
    #[test]
    fn data_urls_decode_and_remote_urls_are_refused_by_source_bytes() {
        let never = 0i128;
        assert_eq!(source_bytes(None, "data:image/png;base64,aGkh", ByteLimits::default(), 0, never).unwrap(), b"hi!");
        assert_eq!(source_bytes(None, "data:,abc", ByteLimits::default(), 0, never).unwrap(), b"abc");
        let err = source_bytes(None, "https://example.com/x.png", ByteLimits::default(), 0, never).unwrap_err();
        assert_eq!(err.message, "image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls");
        for url in [
            "http://example.com/x.png",
            "ftp://example.com/x.png",
            "HTTPS://example.com/x.png",
            "file:///etc/passwd",
        ] {
            let err = source_bytes(None, url, ByteLimits::default(), 0, never).unwrap_err();
            assert_eq!(err.message, "images require data URLs or public HTTPS URLs");
        }
        let err = source_bytes(
            None,
            "data:,abc",
            ByteLimits::default(),
            MAX_REQUEST_BYTES - 2,
            never,
        )
        .unwrap_err();
        assert_eq!(err.message, "the request's images exceed 20 MB encoded");
        let err = source_bytes(
            None,
            "data:,abc",
            ByteLimits { each: 2, total: 32 << 20 },
            0,
            never,
        )
        .unwrap_err();
        assert_eq!(
            err.message,
            "image is empty or exceeds the encoded byte limit of 2 bytes"
        );
    }

    /// Upstream: `images.zig:352  test "placeholders expand to each image's
    /// tokens, the history and cache key with them"`.
    #[test]
    fn placeholders_expand_to_each_images_tokens_history_and_cache_key() {
        let v = FakeVision::default();
        let text = test_text("expand");
        let msgs = messages(
            r#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}}, {"type": "text", "text": "x"}]},
 {"role": "assistant", "content": "y"},
 {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFcde"}}]}]"#,
        );
        let ids = [1u32, 64, 2, 3, 64, 4];
        let x = expand(Some(&v), None, &text, &msgs, &ids, 4)
            .unwrap()
            .unwrap();
        assert_eq!(x.ids, vec![1, 64, 64, 2, 3, 64, 64, 64, 4]);
        assert_eq!(x.history_len, 5);
        assert_eq!(x.images[0].at, 1);
        assert_eq!(x.images[1].at, 5);
        assert_eq!(x.images[0].content_size, Some([16, 16]));
        assert!(x.cache_key[1] >= 0x8000_0000 && x.cache_key[1] != x.cache_key[2]);
        assert_eq!(x.cache_key[3], 2);
        let err = expand(Some(&v), None, &text, &msgs, &[64, 64, 64], 0);
        assert!(err.is_err());
    }

    /// Upstream: `images.zig:387  test "a wrapped image: the server writes the
    /// wrapper around each image's rows, in the history count too"`.
    #[test]
    fn a_wrapped_image_writes_the_wrapper_around_each_images_rows() {
        let v = FakeVision {
            wrap: Some([7, 8]),
            ..FakeVision::default()
        };
        let text = test_text("wrap");
        let msgs = messages(
            r#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}}]},
 {"role": "assistant", "content": "y"},
 {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFcde"}}]}]"#,
        );
        let x = expand(Some(&v), None, &text, &msgs, &[1, 64, 2, 64, 3], 3)
            .unwrap()
            .unwrap();
        assert_eq!(x.ids, vec![1, 7, 64, 64, 8, 2, 7, 64, 64, 64, 8, 3]);
        assert_eq!(x.history_len, 6);
        assert_eq!(x.images[0].at, 2);
        assert_eq!(x.images[1].at, 7);
        assert_eq!(x.cache_key[1], crate::image_key::open(b'a' as u64));
        assert_eq!(x.cache_key[4], crate::image_key::close(b'a' as u64));
        assert!(x.cache_key[2] >= 0x8000_0000);
    }

    /// Upstream: `images.zig:410  test "a prepare error the engine words is
    /// refused in the engine's words, others in the server's"`.
    #[test]
    fn a_prepare_error_the_engine_words_is_refused_in_the_engines_words() {
        let text = test_text("errors");
        let msgs = messages(
            r#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}}]}]"#,
        );
        let mut v = FakeVision {
            error: Some("NoJpegLibrary"),
            ..FakeVision::default()
        };
        let err = expand(Some(&v), None, &text, &msgs, &[64], 0).unwrap_err();
        assert_eq!(err.message, "image 1: JPEG images need the decoder library");
        v.error = Some("boom");
        let err = expand(Some(&v), None, &text, &msgs, &[64], 0).unwrap_err();
        assert_eq!(err.message, "image 1 could not be decoded; send PNG, JPEG or WebP");
    }

    /// Upstream: `images.zig:439  test "--vision-urls: an https part's bytes
    /// come from the fetch, within what the request has left"`.
    #[test]
    fn vision_urls_an_https_parts_bytes_come_from_the_fetch_within_what_the_request_has_left() {
        let text = test_text("fetch");
        let limits = Mutex::new(Vec::<usize>::new());
        let fetch = Fetch {
            get: &|url, max_bytes, _deadline, _media| {
                limits.lock().unwrap().push(max_bytes);
                if url == "https://e.com/a.jpg" {
                    Ok(b"\xff\xd8\xffxyz".to_vec())
                } else {
                    Err("image download returned HTTP 404".into())
                }
            },
        };
        let v = FakeVision::default();
        let msgs = messages(
            r#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}},
  {"type": "image_url", "image_url": {"url": "https://e.com/a.jpg"}}]}]"#,
        );
        let x = expand(Some(&v), Some(&fetch), &text, &msgs, &[1, 64, 64, 2], 0)
            .unwrap()
            .unwrap();
        assert_eq!(x.ids, vec![1, 64, 64, 64, 64, 64, 2]);
        assert_eq!(x.images[1].at, 3);
        assert_eq!(limits.lock().unwrap()[0], MAX_IMAGE_BYTES);
        let missing = messages(
            r#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://e.com/gone.png"}}]}]"#,
        );
        let err = expand(Some(&v), Some(&fetch), &text, &missing, &[64], 0).unwrap_err();
        assert_eq!(err.message, "image download returned HTTP 404");
        let err = expand(Some(&v), None, &text, &missing, &[64], 0).unwrap_err();
        assert_eq!(
            err.message,
            "image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls"
        );
    }

    /// Upstream: `image_share_test.zig:41` and `:69` — the request split
    /// divides the budget by the request's count, the fixed split by the
    /// image limit.
    #[test]
    fn image_share_request_splits_by_count_and_fixed_by_limit() {
        let text = test_text("share");
        let one = messages(
            r#"[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,%FF%D8%FFabcd"}}]}]"#,
        );
        let pair = messages(
            r#"[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,%FF%D8%FFab"}},
{"type":"image_url","image_url":{"url":"data:,%FF%D8%FFcde"}}]}]"#,
        );
        let mut v = FakeVision {
            image_tokens: 8,
            ..FakeVision::default()
        };
        let x = expand(Some(&v), None, &text, &one, &[1, 64, 2], 0)
            .unwrap()
            .unwrap();
        assert_eq!(*v.caps.lock().unwrap(), vec![8]);
        assert_eq!(x.ids, vec![1, 64, 64, 64, 64, 2]);
        assert_eq!(x.images[0].tokens, 4);
        v.caps.lock().unwrap().clear();
        let four = messages(
            r#"[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,%FF%D8%FFabcd"}},
{"type":"image_url","image_url":{"url":"data:,%FF%D8%FFabcd"}},{"type":"image_url","image_url":{"url":"data:,%FF%D8%FFabcd"}},
{"type":"image_url","image_url":{"url":"data:,%FF%D8%FFabcd"}}]}]"#,
        );
        let x = expand(Some(&v), None, &text, &four, &[1, 64, 64, 64, 64, 2], 0)
            .unwrap()
            .unwrap();
        assert_eq!(*v.caps.lock().unwrap(), vec![2, 2, 2, 2]);
        assert_eq!(x.images.iter().map(|i| i.tokens).sum::<u32>(), 8);
        v.share = tensorfold_engine::ImageShare::Fixed;
        v.caps.lock().unwrap().clear();
        let first = expand(Some(&v), None, &text, &one, &[1, 64, 2], 0)
            .unwrap()
            .unwrap();
        assert_eq!(*v.caps.lock().unwrap(), vec![2]);
        assert_eq!(first.ids, vec![1, 64, 64, 2]);
        v.caps.lock().unwrap().clear();
        let second = expand(Some(&v), None, &text, &pair, &[1, 64, 64, 2], 0)
            .unwrap()
            .unwrap();
        assert_eq!(*v.caps.lock().unwrap(), vec![2, 2]);
        assert_eq!(second.ids, vec![1, 64, 64, 64, 64, 2]);
        assert_eq!(first.cache_key[1], second.cache_key[1]);
        // a fixed share that divides into nothing is refused
        v.image_tokens = 3;
        v.share = tensorfold_engine::ImageShare::Fixed;
        let err = expand(Some(&v), None, &text, &four, &[1, 64, 64, 64, 64, 2], 0).unwrap_err();
        assert_eq!(
            err.message,
            "image 1: the visual-token budget (--vision-image-tokens 3) leaves no share for 4 images (--vision-max-images)"
        );
        v.share = tensorfold_engine::ImageShare::Request;
        let err = expand(Some(&v), None, &text, &four, &[1, 64, 64, 64, 64, 2], 0).unwrap_err();
        assert_eq!(err.message, "the image count exceeds the visual-token budget");
    }

    /// Upstream: `images.zig:478` test "video parts: counted from the
    /// request, refused past two, and the template's placeholders checked".
    #[test]
    fn video_parts_counted_refused_past_two_and_placeholders_checked() {
        let text = test_text("video");
        fn fake_video_prepare(
            _: tensorfold_engine::VideoSource<'_>,
            _: u32,
            _: u32,
        ) -> Result<tensorfold_engine::PreparedVideo, tensorfold_engine::vision::PrepareError>
        {
            Ok(tensorfold_engine::PreparedVideo::default())
        }
        static PREPARE: fn(
            tensorfold_engine::VideoSource<'_>,
            u32,
            u32,
        ) -> Result<tensorfold_engine::PreparedVideo, tensorfold_engine::vision::PrepareError> =
            fake_video_prepare;
        let prepare = &PREPARE;
        let v = FakeVision {
            video_offer: Some(VideoOffer {
                prepare,
                video_token: 8,
                video_text: "",
                group_open: 6,
                group_close: 7,
                time_first: None,
                markers: Vec::new(),
                video_tokens: 64,
                max_videos: 2,
                max_frames: 256,
            }),
            ..FakeVision::default()
        };
        let three = messages(
            r#"[{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}},
  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}},
  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}}]}]"#,
        );
        let err = expand(Some(&v), None, &text, &three, &[8, 8, 8], 0).unwrap_err();
        assert_eq!(err.message, "a request supports at most 2 videos");
        let err = expand(Some(&v), None, &text, &three, &[8], 0).unwrap_err();
        assert_eq!(err.kind, crate::errors::Kind::Server);
        // placeholder checks happen before any video fetch
        let none = messages(
            r#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,x"}},
  {"type": "image_url", "image_url": {"url": "data:,x"}}, {"type": "image_url", "image_url": {"url": "data:,x"}},
  {"type": "image_url", "image_url": {"url": "data:,x"}}, {"type": "image_url", "image_url": {"url": "data:,x"}}]}]"#,
        );
        let err = expand(Some(&v), None, &text, &none, &[1, 2], 0).unwrap_err();
        assert!(err.message.contains("the chat template wrote no image placeholder for 5 image parts"));
        let err = expand(Some(&v), None, &text, &none, &[1, 64], 0).unwrap_err();
        assert_eq!(
            err.message,
            "the chat template wrote 1 image placeholders for 5 image parts"
        );
    }

    /// Port-added: an image in pieces gets each piece's tokens around its
    /// rows (mirrors `image_pieces.zig:33`).
    #[test]
    fn an_image_in_pieces_keeps_each_pieces_tokens_around_its_rows() {
        struct Pieced;
        impl tensorfold_engine::Vision for Pieced {
            fn prepare(
                &self,
                bytes: &[u8],
                _max_tokens: u32,
            ) -> Result<PreparedImage, tensorfold_engine::vision::PrepareError> {
                Ok(PreparedImage {
                    pixels: Vec::new(),
                    gh: 1,
                    gw: 1,
                    tokens: 3,
                    content_size: None,
                    hash: u64::from(bytes[3]),
                    pieces: vec![
                        Piece {
                            pixels: Vec::new(),
                            gh: 1,
                            gw: 1,
                            tokens: 2,
                            before: vec![3],
                            after: vec![4],
                        },
                        Piece {
                            pixels: Vec::new(),
                            gh: 1,
                            gw: 1,
                            tokens: 1,
                            before: vec![5],
                            after: vec![6],
                        },
                    ],
                    frame: None,
                })
            }
            fn image_token(&self) -> u32 {
                9
            }
            fn image_tokens(&self) -> u32 {
                64
            }
            fn max_images(&self) -> u32 {
                4
            }
        }
        let text = test_text("pieces");
        let msgs = messages(
            r#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFa"}}]},
 {"role": "assistant", "content": "y"},
 {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFb"}}]}]"#,
        );
        let x = expand(Some(&Pieced), None, &text, &msgs, &[1, 9, 2, 9], 3)
            .unwrap()
            .unwrap();
        assert_eq!(
            x.ids,
            vec![1, 3, 9, 9, 4, 5, 9, 6, 2, 3, 9, 9, 4, 5, 9, 6]
        );
        assert_eq!(x.history_len, 9);
        assert_eq!(x.images.len(), 4);
        assert_eq!(x.images[1].tokens, 1);
        assert_eq!(x.cache_key[1], crate::image_key::open(b'a' as u64));
        assert_eq!(x.cache_key[7], crate::image_key::close(b'a' as u64));
        assert_eq!(x.cache_key[6], crate::image_key::row(b'a' as u64, 2));
    }

}
