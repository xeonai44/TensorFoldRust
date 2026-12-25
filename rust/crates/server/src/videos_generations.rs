//! POST /v1/videos request validation: the checked [`Spec`] the job store
//! takes, before any engine work.
//!
//! Port of `zig/src/server/videos_generations.zig` (351 lines). The HTTP route
//! and async job store are tracked gaps; the field checks, `prepare`,
//! `defaultFrames`, `sideOf`, `lorasOf` and `refuseAdmit` are ported whole.

use crate::errors::Refused;
use crate::images;
use crate::video_jobs_types::{LoraPick, Spec};
use serde_json::Value;
use tensorfold_engine::image::LoraPick as EngineLoraPick;
use tensorfold_engine::video::{VideoError, VideoInfo, VideoObserver, VideoProgress, VideoRequest};

/// The most bytes one prompt may hold.
///
/// Upstream: `max_prompt_bytes` (videos_generations.zig:22).
pub const MAX_PROMPT_BYTES: usize = 16 * 1024;
/// The most bytes one encoded first frame may hold.
///
/// Upstream: `max_first_frame` (videos_generations.zig:24).
pub const MAX_FIRST_FRAME: usize = 16 << 20;
/// The defaults a request with no size asks for, clipped to the engine's own
/// bounds.
///
/// Upstream: `default_width`/`default_height` (videos_generations.zig:26).
pub const DEFAULT_WIDTH: u16 = 1024;
pub const DEFAULT_HEIGHT: u16 = 576;
/// The seed of a request that names none, as on the image route.
///
/// Upstream: `default_seed` (videos_generations.zig:29).
pub const DEFAULT_SEED: u64 = 42;
/// The most runtime LoRAs one request stacks.
///
/// Upstream: `max_loras` (videos_generations.zig:31).
pub const MAX_LORAS: usize = 8;

/// The fields this route answers; every other key is refused by name.
///
/// Upstream: `served_fields` (videos_generations.zig:34).
pub const SERVED_FIELDS: [&str; 10] = [
    "model",
    "prompt",
    "negative_prompt",
    "width",
    "height",
    "frames",
    "fps",
    "seed",
    "first_frame",
    "loras",
];

/// Keys with a documented image/video API meaning this slice does not serve.
///
/// Upstream: `named_unsupported` (videos_generations.zig:36).
pub const NAMED_UNSUPPORTED: [&str; 8] = [
    "size",
    "seconds",
    "duration",
    "n",
    "response_format",
    "quality",
    "style",
    "user",
];

/// The server config fields the validation reads.
pub struct Config<'a> {
    pub served_name: &'a str,
    pub model_ids: &'a [String],
}

fn listed(names: &[&str], key: &str) -> bool {
    names.contains(&key)
}

/// The smallest frame count the engine's lattice admits at or above its
/// minimum.
///
/// Upstream: `defaultFrames` (videos_generations.zig:211).
pub fn default_frames(cap: &VideoInfo) -> u32 {
    if cap.frame_stride == 0 {
        return cap.max_frames;
    }
    let lo = cap.min_frames.max(cap.frame_offset);
    let rem = (lo - cap.frame_offset) % cap.frame_stride;
    let first = u64::from(lo) + u64::from((cap.frame_stride - rem) % cap.frame_stride);
    if first > u64::from(cap.max_frames) {
        cap.max_frames
    } else {
        first as u32
    }
}

fn side_of(raw: &Value, name: &str, default: u16) -> Result<u16, Refused> {
    let Some(v) = raw.get(name) else {
        return Ok(default);
    };
    let Some(n) = crate::json::int64(v) else {
        return Err(Refused::request(format!(
            "{name} must be an integer from 0 through 65535"
        )));
    };
    if !(0..=u16::MAX as i64).contains(&n) {
        return Err(Refused::request(format!(
            "{name} must be an integer from 0 through 65535"
        )));
    }
    Ok(n as u16)
}

/// `loras`: a list of adapter names, or of `{"name": ..., "scale": ...}`
/// (scale 1 when left out).
///
/// Upstream: `lorasOf` (videos_generations.zig:252).
pub fn loras_of(cap: &VideoInfo, raw: &Value) -> Result<Vec<LoraPick>, Refused> {
    let Some(v) = crate::json::field(raw, "loras") else {
        return Ok(Vec::new());
    };
    if !cap.loras {
        return Err(Refused::request(
            "loras is not supported by this video engine",
        ));
    }
    const MESSAGE: &str = "loras must be a list of adapter names or of {\"name\": ..., \"scale\": ...} objects";
    let Some(items) = v.as_array() else {
        return Err(Refused::request(MESSAGE));
    };
    if items.len() > MAX_LORAS {
        return Err(Refused::request(format!(
            "loras takes at most {MAX_LORAS} adapters"
        )));
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let pick = match item {
            Value::String(s) => LoraPick {
                name: s.clone(),
                scale: 1.0,
            },
            Value::Object(o) => {
                for key in o.keys() {
                    if key != "name" && key != "scale" {
                        return Err(Refused::request(format!(
                            "unknown loras field: {key}"
                        )));
                    }
                }
                let Some(name) = crate::json::str_field(item, "name") else {
                    return Err(Refused::request(MESSAGE));
                };
                let mut scale = 1.0f32;
                if let Some(s) = crate::json::field(item, "scale") {
                    let Some(given) = crate::json::float64(s) else {
                        return Err(Refused::request("a lora's scale must be a number"));
                    };
                    if !given.is_finite() || given.abs() > 16.0 {
                        return Err(Refused::request(
                            "a lora's scale must be a finite number from -16 to 16",
                        ));
                    }
                    scale = given as f32;
                }
                LoraPick {
                    name: name.to_string(),
                    scale,
                }
            }
            _ => return Err(Refused::request(MESSAGE)),
        };
        if pick.name.is_empty()
            || pick.name.len() > 128
            || pick.name.starts_with('.')
        {
            return Err(Refused::request(
                "a lora's name must be a file name in the server's LoRA folder",
            ));
        }
        if !pick
            .name
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, b'.' | b'_' | b'-'))
        {
            return Err(Refused::request(
                "a lora's name must be a file name in the server's LoRA folder (letters, digits, '.', '_' and '-')",
            ));
        }
        out.push(pick);
    }
    Ok(out)
}

/// A probe observer that accepts every frame, letting `VideoInfo.admit` see a
/// real observer when the engine reports progress.
struct Accept;

impl VideoObserver for Accept {
    fn publish(&mut self, _progress: VideoProgress) -> bool {
        true
    }
}

/// P1-1's admission verdict, in the route's own named refusals.
///
/// Upstream: `refuseAdmit` (videos_generations.zig:291).
pub fn refuse_admit(
    cap: &VideoInfo,
    prompt_len: usize,
    negative_len: usize,
    e: VideoError,
) -> Refused {
    match e {
        VideoError::Width => Refused::request(format!("width must be from 1 to {}", cap.max_width)),
        VideoError::Height => {
            Refused::request(format!("height must be from 1 to {}", cap.max_height))
        }
        VideoError::FrameCount => Refused::request(format!(
            "frames must be from {} to {} and land every {} frames after {}",
            cap.min_frames, cap.max_frames, cap.frame_stride, cap.frame_offset
        )),
        VideoError::Fps => Refused::request(format!(
            "fps must be a finite number from {} to {}",
            cap.min_fps, cap.max_fps
        )),
        VideoError::PixelFrames => Refused::request(format!(
            "width x height x frames is past the {} pixel-frame limit",
            cap.max_pixel_frames
        )),
        VideoError::PromptTokens => Refused::request(format!(
            "a prompt of {prompt_len} tokens exceeds the maximum allowed length of {} tokens",
            cap.max_prompt_tokens
        )),
        VideoError::NegativeTokens => Refused::request(format!(
            "a prompt of {negative_len} tokens exceeds the maximum allowed length of {} tokens",
            cap.max_negative_tokens
        )),
        VideoError::Observer => {
            Refused::request("this video engine does not report frame progress")
        }
        VideoError::Loras => Refused::request("loras is not supported by this video engine"),
        VideoError::ImageToVideo => {
            Refused::request("first_frame is not supported by this video engine")
        }
        VideoError::Limits => Refused::request("this video engine's limits are unusable"),
    }
}

/// One checked request: exactly what the engine's video host needs.
///
/// Upstream: `prepare` (videos_generations.zig:154).
pub fn prepare(
    config: &Config<'_>,
    cap: &VideoInfo,
    raw: &Value,
    encode: &dyn Fn(&str) -> Result<Vec<u32>, Refused>,
) -> Result<Spec, Refused> {
    let Some(obj) = raw.as_object() else {
        return Err(Refused::request("videos request body must be a JSON object"));
    };
    for key in obj.keys() {
        if listed(&SERVED_FIELDS, key) {
            continue;
        }
        if key == "stream" {
            return Err(Refused::request(
                "stream is not supported: SSE video progress is a separate review",
            ));
        }
        if listed(&NAMED_UNSUPPORTED, key) {
            return Err(Refused::request(format!(
                "{key} is not supported: send width, height, frames and fps"
            )));
        }
        return Err(Refused::request(format!(
            "unknown videos request field: {key}"
        )));
    }
    let Some(model) = crate::json::str_field(raw, "model") else {
        return Err(Refused::request(format!(
            "model is required: send {}",
            config.served_name
        )));
    };
    if !config.model_ids.iter().any(|known| known == model) {
        return Err(Refused::request(format!(
            "model {} is not served here: send {}",
            crate::pyrepr::repr(&serde_json::json!(model)),
            config.served_name
        )));
    }
    let Some(asked) = crate::json::str_field(raw, "prompt") else {
        return Err(Refused::request("prompt must be a non-empty string"));
    };
    let prompt = crate::reply_text::py_strip(asked);
    if prompt.is_empty() {
        return Err(Refused::request("prompt must be a non-empty string"));
    }
    if prompt.len() > MAX_PROMPT_BYTES {
        return Err(Refused::request(format!(
            "prompt must be at most {MAX_PROMPT_BYTES} bytes"
        )));
    }
    let prompt_ids = encode(prompt)?;
    let negative: &str = match raw.get("negative_prompt") {
        Some(Value::String(s)) => s,
        Some(_) => return Err(Refused::request("negative_prompt must be a string")),
        None => "",
    };
    let excluded = crate::reply_text::py_strip(negative);
    if excluded.len() > MAX_PROMPT_BYTES {
        return Err(Refused::request(format!(
            "prompt must be at most {MAX_PROMPT_BYTES} bytes"
        )));
    }
    let negative_ids = if excluded.is_empty() {
        Vec::new()
    } else {
        encode(excluded)?
    };
    let width = side_of(
        raw,
        "width",
        DEFAULT_WIDTH.min(cap.max_width),
    )?;
    let height = side_of(
        raw,
        "height",
        DEFAULT_HEIGHT.min(cap.max_height),
    )?;
    let frames = match raw.get("frames") {
        Some(v) => {
            let Some(n) = crate::json::int64(v) else {
                return Err(Refused::request(
                    "frames must be an integer from 1 through 4294967295",
                ));
            };
            if !(1..=u32::MAX as i64).contains(&n) {
                return Err(Refused::request(
                    "frames must be an integer from 1 through 4294967295",
                ));
            }
            n as u32
        }
        None => default_frames(cap),
    };
    let fps: f32 = match raw.get("fps") {
        Some(v) => {
            let Some(n) = crate::json::float64(v) else {
                return Err(Refused::request("fps must be a number"));
            };
            if !n.is_finite() || n <= 0.0 || n > f32::MAX as f64 {
                return Err(Refused::request(
                    "fps must be a finite number above 0",
                ));
            }
            n as f32
        }
        None => cap.min_fps,
    };
    let mut seed = DEFAULT_SEED;
    if let Some(v) = raw.get("seed") {
        let message = "seed must be an integer from 0 through 18446744073709551615";
        let n = match v {
            Value::Number(n) if n.is_i64() || n.is_u64() => n.as_u64(),
            _ => None,
        };
        match n {
            Some(v) => seed = v,
            None => return Err(Refused::request(message)),
        }
    }
    let mut first_frame: Option<Vec<u8>> = None;
    if let Some(v) = crate::json::field(raw, "first_frame") {
        if !cap.image_to_video {
            return Err(Refused::request(
                "first_frame is not supported by this video engine",
            ));
        }
        let Some(text) = v.as_str() else {
            return Err(Refused::request(
                "first_frame must be a data URL string",
            ));
        };
        first_frame = Some(images::data_bytes_of(
            text,
            MAX_FIRST_FRAME,
            "first frame",
        )?);
    }
    let loras = loras_of(cap, raw)?;
    // Probe the engine's admission rules with the checked fields.
    let engine_loras: Vec<EngineLoraPick<'_>> = loras
        .iter()
        .map(|pick| EngineLoraPick {
            name: &pick.name,
            scale: pick.scale,
        })
        .collect();
    {
        let request = VideoRequest {
            prompt: &prompt_ids,
            negative: &negative_ids,
            width,
            height,
            frames,
            fps,
            seed,
            result: Default::default(),
            clip: Vec::new(),
            observer: if cap.progress {
                Some(Box::new(Accept))
            } else {
                None
            },
            first_frame: first_frame.as_deref(),
            loras: &engine_loras,
        };
        if let Err(e) = cap.admit(&request) {
            return Err(refuse_admit(cap, prompt_ids.len(), negative_ids.len(), e));
        }
    }
    Ok(Spec {
        prompt: prompt_ids,
        negative: negative_ids,
        width,
        height,
        frames,
        fps,
        seed,
        model: model.to_string(),
        first_frame,
        loras,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host_caps() -> VideoInfo {
        VideoInfo {
            max_width: 2048,
            max_height: 2048,
            min_frames: 1,
            max_frames: 64,
            frame_stride: 1,
            frame_offset: 0,
            min_fps: 1.0,
            max_fps: 60.0,
            max_pixel_frames: 2048 * 2048 * 64,
            max_prompt_tokens: 4096,
            max_negative_tokens: 4096,
            progress: true,
            loras: false,
            image_to_video: false,
        }
    }

    fn config(ids: &[String]) -> Config<'_> {
        Config {
            served_name: "m",
            model_ids: ids,
        }
    }

    fn byte_encode(text: &str) -> Result<Vec<u32>, Refused> {
        Ok(text.bytes().map(u32::from).collect())
    }

    /// Upstream: `videos_generations_test.zig:238  test "strict refusals name
    /// the field, the nested field and the capability"`.
    #[test]
    fn strict_refusals_name_the_field_nested_field_and_capability() {
        let ids = vec!["m".to_string()];
        let cfg = config(&ids);
        let cap = host_caps();
        let cases: [(&str, &str); 11] = [
            ("{\"model\":\"m\",\"prompt\":\"x\",\"top_p\":1}", "unknown videos request field: top_p"),
            ("{\"model\":\"m\",\"prompt\":\"x\",\"stream\":true}", "stream is not supported"),
            ("{\"model\":\"m\",\"prompt\":\"x\",\"seconds\":4}", "seconds is not supported"),
            ("{\"model\":\"m\",\"prompt\":\"x\",\"width\":0}", "width must be from 1 to 2048"),
            ("{\"model\":\"m\",\"prompt\":\"x\",\"frames\":65}", "frames must be from 1 to 64"),
            ("{\"model\":\"m\",\"prompt\":\"x\",\"fps\":0}", "fps must be a finite number above 0"),
            ("{\"model\":\"m\",\"prompt\":\"\"}", "prompt must be a non-empty string"),
            ("{\"model\":\"n\",\"prompt\":\"x\"}", "model 'n' is not served here"),
            ("{\"model\":\"m\",\"prompt\":\"x\",\"first_frame\":\"data:image/png;base64,AA==\"}", "first_frame is not supported"),
            ("{\"model\":\"m\",\"prompt\":\"x\",\"loras\":[\"default\"]}", "loras is not supported"),
            ("{\"model\":\"m\",\"prompt\":\"x\",\"loras\":[{\"name\":\"a\",\"scale\":1,\"nope\":true}]}", "loras is not supported"),
        ];
        for (body, want) in cases {
            let raw: Value = serde_json::from_str(body).unwrap();
            let err = prepare(&cfg, &cap, &raw, &byte_encode).unwrap_err();
            assert!(err.message.contains(want), "{body}: {}", err.message);
        }
        let mut lora_cap = host_caps();
        lora_cap.loras = true;
        let raw: Value = serde_json::from_str(
            "{\"model\":\"m\",\"prompt\":\"x\",\"loras\":[{\"name\":\"a\",\"scale\":1,\"nope\":true}]}",
        )
        .unwrap();
        let err = prepare(&cfg, &lora_cap, &raw, &byte_encode).unwrap_err();
        assert_eq!(err.message, "unknown loras field: nope");
    }

    /// Port-added: a valid body is prepared with defaults and the requested
    /// fields, and loras reach the spec in order.
    #[test]
    fn a_valid_request_prepares_with_defaults_clipped_to_the_engine() {
        let ids = vec!["m".to_string()];
        let cfg = config(&ids);
        let mut cap = host_caps();
        cap.loras = true;
        let raw: Value = serde_json::from_str(
            "{\"model\":\"m\",\"prompt\":\"waves\",\"width\":64,\"height\":64,\"frames\":4,\"fps\":24,\"loras\":[\"default\",{\"name\":\"neg\",\"scale\":-0.5}]}",
        )
        .unwrap();
        let spec = prepare(&cfg, &cap, &raw, &byte_encode).unwrap();
        assert_eq!(spec.model, "m");
        assert_eq!(spec.prompt, b"waves".iter().map(|&b| u32::from(b)).collect::<Vec<_>>());
        assert_eq!((spec.width, spec.height, spec.frames, spec.fps), (64, 64, 4, 24.0));
        assert_eq!(spec.seed, DEFAULT_SEED);
        assert_eq!(spec.loras.len(), 2);
        assert_eq!(spec.loras[0].name, "default");
        assert_eq!(spec.loras[1].scale, -0.5);
        // defaults clip to a smaller engine's bounds
        let mut small = host_caps();
        small.max_width = 640;
        small.max_height = 480;
        let raw: Value = serde_json::from_str("{\"model\":\"m\",\"prompt\":\"x\"}").unwrap();
        let spec = prepare(&cfg, &small, &raw, &byte_encode).unwrap();
        assert_eq!((spec.width, spec.height), (640, 480));
        assert_eq!(spec.frames, 1);
        assert_eq!(spec.fps, 1.0);
        // width and height errors come from admit
        let raw: Value = serde_json::from_str("{\"model\":\"m\",\"prompt\":\"x\",\"width\":0}").unwrap();
        assert_eq!(
            prepare(&cfg, &cap, &raw, &byte_encode).unwrap_err().message,
            "width must be from 1 to 2048"
        );
        // first_frame is read as a data URL and bounded as "first frame"
        let mut i2v = host_caps();
        i2v.image_to_video = true;
        let raw: Value = serde_json::from_str("{\"model\":\"m\",\"prompt\":\"x\",\"first_frame\":\"data:image/png;base64,AA==\"}").unwrap();
        let spec = prepare(&cfg, &i2v, &raw, &byte_encode).unwrap();
        assert_eq!(spec.first_frame, Some(vec![0u8]));
    }

    /// Port-added: defaultFrames follows the engine lattice.
    #[test]
    fn default_frames_is_the_first_lattice_point_above_the_minimum() {
        let mut cap = host_caps();
        cap.min_frames = 5;
        cap.frame_stride = 4;
        cap.frame_offset = 1;
        assert_eq!(default_frames(&cap), 5);
        cap.min_frames = 6;
        assert_eq!(default_frames(&cap), 9);
        cap.max_frames = 7;
        assert_eq!(default_frames(&cap), 7);
        assert_eq!(
            refuse_admit(&host_caps(), 3, 2, VideoError::PromptTokens).message,
            "a prompt of 3 tokens exceeds the maximum allowed length of 4096 tokens"
        );
        assert_eq!(
            refuse_admit(&host_caps(), 3, 2, VideoError::Limits).message,
            "this video engine's limits are unusable"
        );
    }
}
