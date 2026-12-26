//! Image SSE frames under OpenAI's `image_generation` event names, each
//! built as a short-lived JSON payload.
//!
//! Port of `zig/src/server/image_progress_wire.zig` (76 lines): the
//! `image_generation.progress`, `image_generation.partial_image` and
//! `image_generation.completed` payload builders and standard base64. The
//! `Writer` half that writes the SSE frames over `Conn` lives with the image
//! route (`images_route.rs`).

use serde_json::{json, Map, Value};
use tensorfold_engine::image::ImagePreview;

fn item(index: usize, seed: u64, kind: &str) -> Map<String, Value> {
    let mut out = Map::new();
    out.insert("type".into(), Value::String(kind.to_string()));
    out.insert("index".into(), json!(index));
    out.insert("seed".into(), json!(seed));
    out
}

/// Standard base64 with padding (upstream `std.base64.standard.Encoder`).
#[must_use]
pub fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// One `image_generation.progress` event payload.
///
/// Upstream: `Writer.progress` (image_progress_wire.zig:29).
#[must_use]
pub fn progress_value(index: usize, seed: u64, step: u32, total: u32) -> Value {
    let mut out = item(index, seed, "image_generation.progress");
    out.insert("step".into(), json!(step));
    out.insert("total_steps".into(), json!(total));
    Value::Object(out)
}

/// One `image_generation.partial_image` event payload.
///
/// Upstream: `Writer.preview` (image_progress_wire.zig:38).
#[must_use]
pub fn preview_value(
    index: usize,
    seed: u64,
    step: u32,
    total: u32,
    interval: u32,
    picture: &ImagePreview<'_>,
) -> Value {
    let mut out = item(index, seed, "image_generation.partial_image");
    out.insert(
        "partial_image_index".into(),
        json!(step / interval - 1),
    );
    out.insert("step".into(), json!(step));
    out.insert("total_steps".into(), json!(total));
    out.insert("width".into(), json!(picture.width));
    out.insert("height".into(), json!(picture.height));
    out.insert(
        "b64_json".into(),
        Value::String(base64_encode(picture.png)),
    );
    Value::Object(out)
}

/// One `image_generation.completed` event payload.
///
/// Upstream: `Writer.completed` (image_progress_wire.zig:48).
#[must_use]
pub fn completed_value(index: usize, seed: u64, png: &[u8]) -> Value {
    let mut out = item(index, seed, "image_generation.completed");
    out.insert("b64_json".into(), Value::String(base64_encode(png)));
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the wire payloads carry the exact fields and base64 bytes
    /// (`image_generation.progress` / `partial_image` / `completed`).
    #[test]
    fn wire_payloads_have_the_openai_event_names_and_fields() {
        let p = progress_value(0, 7, 1, 5);
        assert_eq!(p["type"], "image_generation.progress");
        assert_eq!(p["index"], 0);
        assert_eq!(p["seed"], 7);
        assert_eq!(p["step"], 1);
        assert_eq!(p["total_steps"], 5);

        let png = b"\x89PNG\r\n\x1a\nABCD";
        let p = preview_value(
            1,
            7,
            2,
            5,
            2,
            &ImagePreview {
                png,
                width: 64,
                height: 64,
            },
        );
        assert_eq!(p["type"], "image_generation.partial_image");
        assert_eq!(p["partial_image_index"], 0);
        assert_eq!(p["step"], 2);
        assert_eq!(p["width"], 64);
        assert_eq!(p["b64_json"], base64_encode(png));
        assert_eq!(base64_encode(b"Man"), "TWFu");
        assert_eq!(base64_encode(b"Ma"), "TWE=");
        assert_eq!(base64_encode(b"M"), "TQ==");

        let p = completed_value(0, 7, png);
        assert_eq!(p["type"], "image_generation.completed");
        assert_eq!(p["b64_json"], base64_encode(png));
    }

    /// Port-added: the partial-image index advances per preview interval.
    #[test]
    fn partial_image_index_advances_with_the_interval() {
        let png = b"png";
        let image = ImagePreview {
            png,
            width: 32,
            height: 16,
        };
        assert_eq!(
            preview_value(2, 9, 4, 8, 2, &image)["partial_image_index"],
            1
        );
        assert_eq!(
            preview_value(2, 9, 6, 8, 2, &image)["partial_image_index"],
            2
        );
        let p = preview_value(2, 9, 4, 8, 2, &image);
        assert_eq!(p["width"], 32);
        assert_eq!(p["height"], 16);
    }
}
