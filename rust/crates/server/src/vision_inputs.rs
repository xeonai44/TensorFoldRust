//! A chat request's `image_url` and `video_url` parts, prepared and replaced
//! by the text Python's frontend expands them to.
//!
//! Port of `zig/src/server/vision_inputs.zig` (354 lines): the content-part
//! classifier, media byte limits, data-URL decoding and the placeholder
//! replacement. The safe host port decodes and prepares images with
//! `tensorfold_core::picture` / `picture_patches` instead of the family's
//! Qwen-Image module, and takes the `--vision-urls` fetch as an optional
//! callback seam (no live fetch is attempted by default). Video decoding
//! needs libtfvideo, so video parts pass parsing and byte limits and then
//! refuse by name.

use crate::errors::Refused;
use crate::images;
use crate::media_fetch;
use serde_json::{Map, Value};
use tensorfold_core::picture::{self, Error as PictureError};
use tensorfold_core::picture_identity;
use tensorfold_core::picture_patches::{self, Patches, Prepared};

/// Upstream: `vision_inputs.zig:11`.
pub const VISION_START: &str = "<|vision_start|>";
/// Upstream: `vision_inputs.zig:12`.
pub const VISION_END: &str = "<|vision_end|>";
/// Upstream: `vision_inputs.zig:13`.
pub const MAX_VIDEO_BYTES: usize = 16 * 1024 * 1024;
/// Upstream: `vision_inputs.zig:14`.
pub const MAX_VIDEOS: usize = 2;
/// Upstream: `vision_inputs.zig:15`.
pub const MAX_BYTES_ONE: usize = 10 * 1024 * 1024;
/// Upstream: `vision_inputs.zig:16`.
pub const MAX_BYTES_ALL: usize = 20 * 1024 * 1024;
/// Upstream: `vision_inputs.zig:17`.
pub const MAX_PIXELS_ALL: u64 = 32 * 1024 * 1024;
/// Upstream: `vision_inputs.zig:18`.
pub const MAX_TOKENS_ONE: u64 = 4096;

const IMAGE_MEDIA: [&str; 3] = ["image/jpeg", "image/png", "image/webp"];
const VIDEO_MEDIA: [&str; 4] = [
    "video/mp4",
    "video/webm",
    "video/quicktime",
    "video/x-matroska",
];

/// A request's prepared messages and the prepared images they expand to.
///
/// Upstream: `vision_inputs.zig:20  pub const Extracted`.
#[derive(Clone, Debug)]
pub struct Extracted {
    pub messages: Value,
    pub images: Vec<Prepared>,
}

/// The kind of a media content part.
///
/// Upstream: `vision_inputs.zig:25  const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Image,
    Video,
}

/// One media content part's classifier result.
///
/// Upstream: `vision_inputs.zig:27  fn mediaPart`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaPart {
    pub kind: Kind,
    pub url: Option<String>,
    pub detail: String,
}

/// The media URL of a content part (`image_url`, `image`, `input_image`,
/// `video_url`, `video`) and its `detail`; else none.
///
/// Upstream: `vision_inputs.zig:29  fn mediaPart`.
pub fn media_part(part: &Value) -> Option<MediaPart> {
    let obj = part.as_object()?;
    let ty = obj.get("type").and_then(Value::as_str);
    let is_video = ty.is_some_and(|t| t == "video_url" || t == "video")
        || obj.get("video_url").is_some();
    if is_video {
        let mut url: Option<String> = None;
        if let Some(vu) = obj.get("video_url") {
            match vu {
                Value::String(s) => url = Some(s.clone()),
                Value::Object(o) => {
                    if let Some(Value::String(u)) = o.get("url") {
                        url = Some(u.clone());
                    }
                }
                _ => {}
            }
        }
        if url.is_none() {
            if let Some(Value::String(v)) = obj.get("video") {
                url = Some(v.clone());
            }
        }
        return Some(MediaPart {
            kind: Kind::Video,
            url,
            detail: "auto".to_string(),
        });
    }
    let is_image = ty.is_some_and(|t| {
        t == "image_url" || t == "image" || t == "input_image"
    }) || obj.get("image_url").is_some()
        || obj.get("image").is_some();
    if !is_image {
        return None;
    }
    let mut url: Option<String> = None;
    let mut detail = "auto".to_string();
    if let Some(iu) = obj.get("image_url") {
        match iu {
            Value::String(s) => url = Some(s.clone()),
            Value::Object(o) => {
                if let Some(Value::String(u)) = o.get("url") {
                    url = Some(u.clone());
                }
                if let Some(Value::String(d)) = o.get("detail") {
                    detail = d.clone();
                }
            }
            _ => {}
        }
    }
    if url.is_none() {
        if let Some(Value::String(im)) = obj.get("image") {
            url = Some(im.clone());
        }
    }
    if let Some(Value::String(d)) = obj.get("detail") {
        detail = d.clone();
    }
    Some(MediaPart {
        kind: Kind::Image,
        url,
        detail,
    })
}

/// Whether any message's content carries an image or video part.
///
/// Upstream: `vision_inputs.zig:63  fn hasImages`.
pub fn has_images(messages: &Value) -> bool {
    let Some(list) = messages.as_array() else {
        return false;
    };
    for m in list {
        let Some(content) = m.get("content").and_then(Value::as_array) else {
            continue;
        };
        if content.iter().any(|p| media_part(p).is_some()) {
            return true;
        }
    }
    false
}

/// The bytes of a `data:` URL, or with `fetch` a public HTTPS URL within
/// `deadline`. Mirrors upstream's refusal wording for missing bases, bad
/// encodings and per-medium byte limits.
///
/// Upstream: `vision_inputs.zig:78  fn dataBytes`.
pub fn data_bytes_with(
    url: &str,
    limit: usize,
    kind: Kind,
    vision_urls: bool,
    fetch: Option<&images::Fetch<'_>>,
    deadline: i128,
) -> Result<Vec<u8>, Refused> {
    if !url.starts_with("data:") {
        if !url.starts_with("https://") {
            return Err(Refused::request(if kind == Kind::Image {
                "images require data URLs or public HTTPS URLs"
            } else {
                "videos require data URLs or public HTTPS URLs"
            }));
        }
        if !vision_urls {
            return Err(Refused::request(
                "image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls",
            ));
        }
        if url.len() > media_fetch::MAX_URL_CHARS {
            return Err(Refused::request("image URL is too long"));
        }
        let Some(fetch) = fetch else {
            return Err(Refused::request(
                "image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls",
            ));
        };
        let accept: &[&str] = if kind == Kind::Image {
            &IMAGE_MEDIA
        } else {
            &VIDEO_MEDIA
        };
        let deadline = media_fetch::within(deadline, media_fetch::TIMEOUT_S);
        return match (fetch.get)(url, limit, deadline, accept) {
            Ok(bytes) => Ok(bytes),
            Err(text) => Err(Refused::request(text)),
        };
    }
    let Some(comma) = url.find(',') else {
        return Err(Refused::request(
            "an image data: URL needs a comma before its bytes",
        ));
    };
    if !url[..comma].ends_with(";base64") {
        return Err(Refused::request(
            "an image data: URL must be base64-encoded",
        ));
    }
    let b64 = &url[comma + 1..];
    if b64.len() % 4 != 0 {
        return Err(Refused::request("an image's base64 bytes are invalid"));
    }
    let bytes = images::base64_decode(b64)
        .ok_or_else(|| Refused::request("an image's base64 bytes are invalid"))?;
    if bytes.len() > limit {
        return Err(Refused::request(if kind == Kind::Image {
            "an image exceeds the 10 MiB limit (20 MiB for a request's media together)"
        } else {
            "a video exceeds the 16 MiB limit (20 MiB for a request's media together)"
        }));
    }
    Ok(bytes)
}

/// `data_bytes_with` without URL fetching: data URLs only.
///
/// Upstream: `vision_inputs.zig:78  fn dataBytes`'s data-URL half.
pub fn data_bytes(url: &str, limit: usize, kind: Kind) -> Result<Vec<u8>, Refused> {
    data_bytes_with(url, limit, kind, false, None, 0)
}

/// Configuration knobs the extraction reads from the server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub vision: bool,
    pub vision_urls: bool,
    pub vision_max_images: usize,
    pub vision_image_tokens: u64,
    pub vision_nemotron: bool,
    pub vision_glm: bool,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            vision: true,
            vision_urls: false,
            vision_max_images: 4,
            vision_image_tokens: 16_384,
            vision_nemotron: false,
            vision_glm: false,
        }
    }
}

/// Qwen-VL's image geometry for the host patch preparation: 14-pixel
/// patches merged 2x2, 56x56 minimum and 1280 * 28 * 28 maximum pixels,
/// CLIP normalization, Pillow resize. Port-added because the family's
/// `qi.prepare` is not linked into the server crate; the placeholder counts
/// and limits match the upstream host path.
fn qwen_patches() -> Patches {
    Patches {
        patch: 14,
        temporal: 1,
        merge: 2,
        min_pixels: 56 * 56,
        max_pixels: 1280 * 28 * 28,
        rescale: 1.0 / 255.0,
        mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
        std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
        resize: tensorfold_core::picture_resample::Kind::Pillow,
        fused: false,
    }
}

/// Prepare one image's bytes at most `cap` tokens, with upstream's refusal
/// wording for oversized bytes, missing decoders and bad aspect ratios.
///
/// Upstream: `vision_inputs.zig:164-206  qi.decode / qi.prepare`.
fn prepare_image(
    bytes: &[u8],
    cap: u64,
    config: &Config,
) -> Result<(Prepared, u64), Refused> {
    let rgb = picture::decode(bytes).map_err(|e| match e {
        PictureError::Oversized => {
            Refused::request("image dimensions exceed the decoded pixel limit")
        }
        PictureError::NoJpegLibrary
        | PictureError::NoWebpLibrary
        | PictureError::JpegLibraryVersion
        | PictureError::WebpLibraryVersion => Refused::request(
            "image inputs need the shared JPEG and PNG decoder, which this server does not have yet",
        ),
        _ => Refused::request("image bytes are invalid or unsupported; use JPEG or PNG"),
    })?;
    let pixels = rgb.width as u64 * rgb.height as u64;
    let cap = cap.min(u32::MAX as u64) as u32;
    let hash = picture_identity::of_bytes(0x51e7, bytes);
    let prepared = picture_patches::prepare_rgb(rgb, hash, &qwen_patches(), cap).map_err(|e| {
        if config.vision_glm {
            Refused::request("the image does not fit the visual-token budget")
        } else if config.vision_nemotron {
            Refused::request("the image's size is outside what the vision tower reads")
        } else {
            match e {
                picture_patches::Error::Picture(pe) => Refused::request(picture::problem(pe)),
                _ => Refused::request("absolute aspect ratio must be smaller than 200"),
            }
        }
    })?;
    Ok((prepared, pixels))
}

fn image_text(prepared: &Prepared, config: &Config) -> String {
    let mut text = String::new();
    let tokens = prepared.tokens as usize;
    if config.vision_nemotron {
        text.push_str("<img>");
        for _ in 0..tokens {
            text.push_str("<image>");
        }
        text.push_str("</img>");
    } else if config.vision_glm {
        text.push_str("<|begin_of_image|>");
        for _ in 0..tokens {
            text.push_str("<|image|>");
        }
        text.push_str("<|end_of_image|>");
    } else {
        text.push_str(VISION_START);
        for _ in 0..tokens {
            text.push_str("<|image_pad|>");
        }
        text.push_str(VISION_END);
    }
    text
}

#[derive(Clone, Debug)]
struct Slot {
    kind: Kind,
    url: Option<String>,
    detail: String,
    msg: usize,
    part: usize,
}

/// A request's images prepared and its media parts replaced by the
/// template's placeholder text; none when the messages carry no media.
/// Needs `config.vision` (upstream's `--vision`).
///
/// Upstream: `vision_inputs.zig:111  pub fn extract`.
pub fn extract(
    messages: Option<&Value>,
    config: &Config,
    fetch: Option<&images::Fetch<'_>>,
    deadline: i128,
) -> Result<Option<Extracted>, Refused> {
    let Some(list) = messages else {
        return Ok(None);
    };
    if !has_images(list) {
        return Ok(None);
    }
    if !config.vision {
        return Err(Refused::request(
            "this server accepts text parts only; image, audio and video inputs are unsupported",
        ));
    }
    let array = list.as_array().expect("has_images checked an array");
    let mut slots: Vec<Slot> = Vec::new();
    for (i, m) in array.iter().enumerate() {
        let Some(obj) = m.as_object() else {
            continue;
        };
        let Some(content) = obj.get("content").and_then(Value::as_array) else {
            continue;
        };
        let role = obj.get("role").and_then(Value::as_str);
        for (j, p) in content.iter().enumerate() {
            let Some(im) = media_part(p) else {
                continue;
            };
            if role.is_some_and(|r| r == "system" || r == "developer") {
                return Err(Refused::request(
                    "a system message cannot contain images or videos",
                ));
            }
            slots.push(Slot {
                kind: im.kind,
                url: im.url,
                detail: im.detail,
                msg: i,
                part: j,
            });
        }
    }
    let n_images = slots.iter().filter(|s| s.kind == Kind::Image).count();
    let n_videos = slots.len() - n_images;
    if n_images > config.vision_max_images {
        return Err(Refused::request(format!(
            "a request may carry at most {} images; this one has {n_images}",
            config.vision_max_images
        )));
    }
    if n_videos > MAX_VIDEOS {
        return Err(Refused::request(format!(
            "a request may carry at most {MAX_VIDEOS} videos; this one has {n_videos}"
        )));
    }
    let budget = config.vision_image_tokens;
    if n_images > 0 && budget < n_images as u64 {
        return Err(Refused::request(
            "the image count exceeds the visual-token budget",
        ));
    }
    let per = if n_images > 0 {
        (budget / n_images as u64).min(MAX_TOKENS_ONE)
    } else {
        0
    };
    let mut images: Vec<Prepared> = Vec::new();
    let mut texts: Vec<String> = Vec::with_capacity(slots.len());
    let mut total_bytes: usize = 0;
    let mut total_pixels: u64 = 0;
    for sl in &slots {
        let Some(url) = sl.url.as_deref() else {
            return Err(Refused::request(if sl.kind == Kind::Image {
                "an image part needs an image_url with a url"
            } else {
                "a video part needs a video_url with a url"
            }));
        };
        let limit = match sl.kind {
            Kind::Image => MAX_BYTES_ONE,
            Kind::Video => MAX_VIDEO_BYTES,
        }
        .min(MAX_BYTES_ALL.saturating_sub(total_bytes));
        let bytes = data_bytes_with(
            url,
            limit,
            sl.kind,
            config.vision_urls,
            fetch,
            deadline,
        )?;
        total_bytes += bytes.len();
        if total_bytes > MAX_BYTES_ALL {
            return Err(Refused::request(
                "a request's images and videos exceed the 20 MiB limit",
            ));
        }
        match sl.kind {
            Kind::Image => {
                let cap = if sl.detail == "low" {
                    per.min(images::LOW_DETAIL_TOKENS as u64)
                } else {
                    per
                };
                let (prepared, pixels) = prepare_image(&bytes, cap, config)?;
                total_pixels += pixels;
                if total_pixels > MAX_PIXELS_ALL {
                    return Err(Refused::request(
                        "a request's images exceed the decoded pixel limit",
                    ));
                }
                if config.vision_nemotron && prepared.tokens as u64 > per {
                    return Err(Refused::request(format!(
                        "an image needs {} visual tokens and this request's images have {per} each: send fewer images, or start the server with a larger --vision-image-tokens",
                        prepared.tokens
                    )));
                }
                texts.push(image_text(&prepared, config));
                images.push(prepared);
            }
            Kind::Video => {
                if config.vision_nemotron {
                    return Err(Refused::request(
                        "video inputs are not supported by the Nemotron CUDA engine yet: send images",
                    ));
                }
                // Upstream decodes with libtfvideo here; the host port has no
                // frame decoder and does not pretend to replace a video with
                // an empty placeholder.
                return Err(Refused::request(
                    "video inputs need the libtfvideo decoder, which this server does not have yet",
                ));
            }
        }
    }
    // the messages with each media part as its text
    let mut out = array.clone();
    let mut k = 0usize;
    while k < slots.len() {
        let i = slots[k].msg;
        let Some(content) = array[i].get("content").and_then(Value::as_array) else {
            k += 1;
            continue;
        };
        let mut parts = content.clone();
        while k < slots.len() && slots[k].msg == i {
            let mut t = Map::new();
            t.insert("type".into(), Value::String("text".into()));
            t.insert("text".into(), Value::String(texts[k].clone()));
            parts[slots[k].part] = Value::Object(t);
            k += 1;
        }
        if let Some(copy_obj) = array[i].as_object() {
            let mut copy = copy_obj.clone();
            copy.insert("content".into(), Value::Array(parts));
            out[i] = Value::Object(copy);
        }
    }
    Ok(Some(Extracted {
        messages: Value::Array(out),
        images,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A real 9x9 indexed PNG from the picture fixture set.
    const PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAkAAAAJAgMAAAHq+N4VAAAADFBMVEUAAQIDBAUGBwgJCgvcTDicAAAAO0lEQVR4nAEwAM//AAABGAC7AdMAdwAzAUsCYwDvEwEHLACrAcMC2wPzBAsAZouwAX6jyAKWu+ADr9P4Hl0PxnCyEqkAAAAASUVORK5CYII=";

    fn png_url() -> String {
        format!("data:image/png;base64,{PNG_B64}")
    }

    fn image_messages() -> Value {
        json!([
            {"role": "user", "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": png_url(), "detail": "auto"}},
            ]},
        ])
    }

    /// Port-added: mediaPart recognizes the aliases, string and object forms,
    /// detail and the video fields.
    #[test]
    fn media_part_classifies_image_and_video_aliases() {
        let p = media_part(&json!({"type": "image_url", "image_url": {"url": "u", "detail": "low"}})).unwrap();
        assert_eq!(p.kind, Kind::Image);
        assert_eq!(p.url.as_deref(), Some("u"));
        assert_eq!(p.detail, "low");
        let p = media_part(&json!({"type": "image_url", "image_url": "u2"})).unwrap();
        assert_eq!(p.url.as_deref(), Some("u2"));
        assert_eq!(p.detail, "auto");
        let p = media_part(&json!({"type": "image", "image": "u3", "detail": "high"})).unwrap();
        assert_eq!(p.url.as_deref(), Some("u3"));
        assert_eq!(p.detail, "high");
        assert_eq!(
            media_part(&json!({"type": "input_image", "image_url": "u4"}))
                .unwrap()
                .kind,
            Kind::Image
        );
        let p = media_part(&json!({"type": "video_url", "video_url": {"url": "v1"}})).unwrap();
        assert_eq!(p.kind, Kind::Video);
        assert_eq!(p.url.as_deref(), Some("v1"));
        assert_eq!(p.detail, "auto");
        let p = media_part(&json!({"video_url": "v2"})).unwrap();
        assert_eq!(p.kind, Kind::Video);
        assert_eq!(p.url.as_deref(), Some("v2"));
        let p = media_part(&json!({"type": "video", "video": "v3"})).unwrap();
        assert_eq!(p.url.as_deref(), Some("v3"));
        assert!(media_part(&json!({"type": "text", "text": "hi"})).is_none());
        assert!(media_part(&json!("text")).is_none());
    }

    /// Port-added: hasImages walks only message content arrays.
    #[test]
    fn has_images_finds_media_in_content() {
        assert!(has_images(&image_messages()));
        assert!(!has_images(&json!([{"role": "user", "content": "hi"}])));
        assert!(!has_images(&json!({"role": "user", "content": []})));
        assert!(!has_images(&json!(null)));
    }

    /// Port-added: data URL decoding and its refusal wording.
    #[test]
    fn data_bytes_decodes_base64_and_refuses_bad_urls() {
        let png = data_bytes(&png_url(), MAX_BYTES_ONE, Kind::Image).unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(
            data_bytes("data:,aGk=", 16, Kind::Image).unwrap_err().message,
            "an image data: URL must be base64-encoded"
        );
        assert_eq!(
            data_bytes("data:image/png;base64", 16, Kind::Image)
                .unwrap_err()
                .message,
            "an image data: URL needs a comma before its bytes"
        );
        assert_eq!(
            data_bytes("data:image/png;base64,***", 16, Kind::Image)
                .unwrap_err()
                .message,
            "an image's base64 bytes are invalid"
        );
        assert_eq!(
            data_bytes("data:image/png;base64,aGkh", 2, Kind::Image)
                .unwrap_err()
                .message,
            "an image exceeds the 10 MiB limit (20 MiB for a request's media together)"
        );
        assert_eq!(
            data_bytes("data:video/mp4;base64,aGkh", 2, Kind::Video)
                .unwrap_err()
                .message,
            "a video exceeds the 16 MiB limit (20 MiB for a request's media together)"
        );
        assert_eq!(
            data_bytes("http://example.com/x.png", 16, Kind::Image)
                .unwrap_err()
                .message,
            "images require data URLs or public HTTPS URLs"
        );
        assert_eq!(
            data_bytes("https://example.com/x.png", 16, Kind::Image)
                .unwrap_err()
                .message,
            "image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls"
        );
        assert_eq!(
            data_bytes("http://example.com/x.mp4", 16, Kind::Video)
                .unwrap_err()
                .message,
            "videos require data URLs or public HTTPS URLs"
        );
    }

    /// Port-added: no media returns none; disabled vision refuses; system
    /// messages cannot carry images; missing URL refuses.
    #[test]
    fn extract_checks_vision_roles_and_missing_urls() {
        let cfg = Config::default();
        assert!(extract(None, &cfg, None, 0).unwrap().is_none());
        assert!(extract(Some(&json!([{"role":"user","content":"hi"}])), &cfg, None, 0)
            .unwrap()
            .is_none());
        let off = Config {
            vision: false,
            ..Default::default()
        };
        assert_eq!(
            extract(Some(&image_messages()), &off, None, 0)
                .unwrap_err()
                .message,
            "this server accepts text parts only; image, audio and video inputs are unsupported"
        );
        let system = json!([{"role":"system","content":[{"type":"image_url","image_url":"x"}]}]);
        assert_eq!(
            extract(Some(&system), &cfg, None, 0).unwrap_err().message,
            "a system message cannot contain images or videos"
        );
        let missing = json!([{"role":"user","content":[{"type":"image_url"}]}]);
        assert_eq!(
            extract(Some(&missing), &cfg, None, 0).unwrap_err().message,
            "an image part needs an image_url with a url"
        );
        let missing_video = json!([{"role":"user","content":[{"type":"video_url"}]}]);
        assert_eq!(
            extract(Some(&missing_video), &cfg, None, 0)
                .unwrap_err()
                .message,
            "a video part needs a video_url with a url"
        );
    }

    /// Port-added: an image data URL is decoded, prepared and its content
    /// part replaced by the Qwen vision placeholder text, leaving the input
    /// untouched.
    #[test]
    fn extract_prepares_images_and_replaces_the_part_with_text() {
        let input = image_messages();
        let snapshot = input.clone();
        let out = extract(Some(&input), &Config::default(), None, 0)
            .unwrap()
            .expect("extracted");
        assert_eq!(input, snapshot);
        assert_eq!(out.images.len(), 1);
        let prepared = &out.images[0];
        assert!(prepared.tokens > 0 && prepared.tokens <= MAX_TOKENS_ONE as u32);
        assert!(prepared.gh > 0 && prepared.gw > 0);
        let content = out.messages[0]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0], json!({"type": "text", "text": "what is this?"}));
        assert_eq!(content[1]["type"], "text");
        let text = content[1]["text"].as_str().unwrap();
        assert!(text.starts_with(VISION_START), "{text:?}");
        assert!(text.ends_with(VISION_END), "{text:?}");
        assert_eq!(
            text,
            format!(
                "{VISION_START}{}{VISION_END}",
                "<|image_pad|>".repeat(prepared.tokens as usize)
            )
        );
        assert_eq!(out.messages[0]["role"], "user");
    }

    /// Port-added: the GLM and Nemotron placeholder wrappers, and low detail
    /// capping the per-image tokens at 256.
    #[test]
    fn extract_honors_placeholder_modes_and_low_detail() {
        let glm = Config {
            vision_glm: true,
            ..Default::default()
        };
        let out = extract(Some(&image_messages()), &glm, None, 0)
            .unwrap()
            .unwrap();
        let text = out.messages[0]["content"][1]["text"].as_str().unwrap();
        assert!(text.starts_with("<|begin_of_image|>"));
        assert!(text.ends_with("<|end_of_image|>"));
        assert!(text.contains("<|image|>"));

        let nem = Config {
            vision_nemotron: true,
            ..Default::default()
        };
        let out = extract(Some(&image_messages()), &nem, None, 0)
            .unwrap()
            .unwrap();
        let text = out.messages[0]["content"][1]["text"].as_str().unwrap();
        assert!(text.starts_with("<img>") && text.ends_with("</img>"));
        assert!(text.contains("<image>"));

        let low = json!([{"role":"user","content":[
            {"type":"image_url","image_url":{"url":png_url(),"detail":"low"}}
        ]}]);
        let out = extract(Some(&low), &Config::default(), None, 0)
            .unwrap()
            .unwrap();
        assert!(out.images[0].tokens > 0 && out.images[0].tokens <= images::LOW_DETAIL_TOKENS);
    }

    /// Port-added: image count, video count and budget limits use upstream's
    /// refusal wording; video bytes are bounded before decoding refuses.
    #[test]
    fn extract_enforces_image_video_and_budget_limits() {
        let no_images = Config {
            vision_max_images: 0,
            ..Default::default()
        };
        assert_eq!(
            extract(Some(&image_messages()), &no_images, None, 0)
                .unwrap_err()
                .message,
            "a request may carry at most 0 images; this one has 1"
        );
        let tiny_budget = Config {
            vision_image_tokens: 0,
            ..Default::default()
        };
        assert_eq!(
            extract(Some(&image_messages()), &tiny_budget, None, 0)
                .unwrap_err()
                .message,
            "the image count exceeds the visual-token budget"
        );
        let three_videos = json!([{"role":"user","content":[
            {"type":"video_url","video_url":{"url":"data:video/mp4;base64,aGkh"}},
            {"type":"video_url","video_url":{"url":"data:video/mp4;base64,aGkh"}},
            {"type":"video_url","video_url":{"url":"data:video/mp4;base64,aGkh"}}
        ]}]);
        assert_eq!(
            extract(Some(&three_videos), &Config::default(), None, 0)
                .unwrap_err()
                .message,
            "a request may carry at most 2 videos; this one has 3"
        );
        let one_video = json!([{"role":"user","content":[
            {"type":"video_url","video_url":{"url":"data:video/mp4;base64,aGkh"}}
        ]}]);
        assert_eq!(
            extract(Some(&one_video), &Config::default(), None, 0)
                .unwrap_err()
                .message,
            "video inputs need the libtfvideo decoder, which this server does not have yet"
        );
        let nem = Config {
            vision_nemotron: true,
            ..Default::default()
        };
        assert_eq!(
            extract(Some(&one_video), &nem, None, 0).unwrap_err().message,
            "video inputs are not supported by the Nemotron CUDA engine yet: send images"
        );
    }
}
