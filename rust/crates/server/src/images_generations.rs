//! POST /v1/images/generations request validation: the checked [`Plan`] the
//! engine's image host needs, before any picture work.
//!
//! Port of `zig/src/server/images_generations.zig` (323 lines). The HTTP route
//! and SSE progress writer are tracked gaps; the constants, `checkFields`,
//! `sideOf`, `lorasOf`, `prepare` and the refusal wording are ported whole.

use crate::errors::Refused;
use crate::images::ByteLimits;
use crate::reply_text::py_strip;
use crate::video_jobs_types::LoraPick;
use serde_json::Value;
use tensorfold_engine::image::ImageInfo;

/// The most bytes one prompt may hold.
///
/// Upstream: `max_prompt_bytes` (images_generations.zig:21).
pub const MAX_PROMPT_BYTES: usize = 16 * 1024;
/// The API's own caps, which the engine's `ImageInfo` may only tighten.
///
/// Upstream: `max_side`..`default_guidance` (images_generations.zig:23).
pub const MAX_SIDE: u16 = 1536;
pub const MAX_PIXELS: u32 = 1_572_864;
pub const MAX_STEPS: u32 = 200;
pub const DEFAULT_SIDE: u16 = 1024;
pub const DEFAULT_STEPS: u32 = 50;
pub const DEFAULT_GUIDANCE: f32 = 3.0;
/// The seed of a request that names none, as on main: picture i uses it plus
/// i, so `n: 1` is unchanged.
///
/// Upstream: `default_seed` (images_generations.zig:30).
pub const DEFAULT_SEED: u64 = 42;

/// The body fields this route answers; `quality` and every other key are
/// refused by name.
///
/// Upstream: `served_fields` (images_generations.zig:33).
pub const SERVED_FIELDS: [&str; 12] = [
    "model",
    "prompt",
    "n",
    "size",
    "response_format",
    "negative_prompt",
    "seed",
    "steps",
    "guidance",
    "stream",
    "preview_interval",
    "loras",
];
/// The most runtime LoRAs one request stacks.
///
/// Upstream: `max_loras` (images_generations.zig:35).
pub const MAX_LORAS: usize = 8;

/// One checked request: exactly what the engine's image host needs.
///
/// Upstream: `Plan` (images_generations.zig:38).
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub prompt: Vec<u32>,
    pub negative: Vec<u32>,
    pub width: u16,
    pub height: u16,
    pub steps: u32,
    pub guidance: f32,
    pub seeds: [u64; 4],
    pub count: u8,
    pub stream: bool,
    pub preview_interval: u32,
    pub loras: Vec<LoraPick>,
}

/// The server configuration the validation reads.
pub struct Config<'a> {
    pub served_name: &'a str,
    pub model_ids: &'a [String],
}

fn listed(names: &[&str], key: &str) -> bool {
    names.contains(&key)
}

/// Refuses every key this route drops: an unserved field by its own sentence,
/// the rest by the name they sent.
///
/// Upstream: `checkFields` (images_generations.zig:116).
pub fn check_fields(body: &Value) -> Result<(), Refused> {
    let Some(obj) = body.as_object() else {
        return Ok(());
    };
    for key in obj.keys() {
        if listed(&SERVED_FIELDS, key) {
            continue;
        }
        if key == "quality" || key == "style" || key == "user" {
            return Err(Refused::request(format!(
                "{key} is not supported by this model"
            )));
        }
        return Err(Refused::request(format!(
            "unknown images request field: {key}"
        )));
    }
    Ok(())
}

/// One side of `size`: a positive multiple of 16 within `most`, or the
/// refusal naming the value and the limit.
///
/// Upstream: `sideOf` (images_generations.zig:128).
pub fn side_of(text: &str, most: u16) -> Result<u16, Refused> {
    let parsed = text.parse::<u32>();
    let Ok(n) = parsed else {
        let sent = crate::pyrepr::repr(&serde_json::json!(text));
        return Err(Refused::request(format!(
            "size {sent} must be a positive multiple of 16"
        )));
    };
    if n == 0 || n % 16 != 0 {
        return Err(Refused::request(format!(
            "size {n} must be a positive multiple of 16"
        )));
    }
    if n > u32::from(most) {
        return Err(Refused::request(format!(
            "size {n} is past the {most} limit a side"
        )));
    }
    Ok(n as u16)
}

/// `loras`: a list of adapter names, or of `{"name": ..., "scale": ...}`
/// (scale 1 when left out).
///
/// Upstream: `lorasOf` (images_generations.zig:46).
pub fn loras_of(cap: &ImageInfo, raw: &Value) -> Result<Vec<LoraPick>, Refused> {
    let Some(v) = crate::json::field(raw, "loras") else {
        return Ok(Vec::new());
    };
    if !cap.loras {
        return Err(Refused::request(
            "loras is not supported by this image engine",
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
            Value::Object(_) => {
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
        // the server does not import the families: these are moss_image's
        // lora.validName rules, which it checks again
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

/// Every check that can refuse the request, then its prompt ids, before
/// anything reaches the engine.
///
/// Upstream: `prepare` (images_generations.zig:142).
pub fn prepare(
    config: &Config<'_>,
    cap: &ImageInfo,
    raw: &Value,
    encode: &dyn Fn(&str) -> Result<Vec<u32>, Refused>,
    _limits: ByteLimits,
) -> Result<Plan, Refused> {
    if !raw.is_object() {
        return Err(Refused::request(
            "images request body must be a JSON object",
        ));
    }
    check_fields(raw)?;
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
    let count = match raw.get("n") {
        Some(v) => {
            let Some(n) = crate::json::int64(v) else {
                return Err(Refused::request("n must be from 1 to 4"));
            };
            if !(1..=4).contains(&n) {
                return Err(Refused::request("n must be from 1 to 4"));
            }
            n
        }
        None => 1,
    };
    let mut width = DEFAULT_SIDE;
    let mut height = DEFAULT_SIDE;
    let most = MAX_SIDE.min(cap.max_side);
    let most_pixels = MAX_PIXELS.min(cap.max_pixels);
    if let Some(v) = raw.get("size") {
        let Some(text) = v.as_str() else {
            return Err(Refused::request("size must be a string like 1024x1024"));
        };
        let Some(split) = text.find('x') else {
            return Err(Refused::request(format!(
                "size {} must be WIDTHxHEIGHT",
                crate::pyrepr::repr(v)
            )));
        };
        width = side_of(&text[..split], most)?;
        height = side_of(&text[split + 1..], most)?;
        let pixels = u32::from(width) * u32::from(height);
        if pixels > most_pixels {
            return Err(Refused::request(format!(
                "size {width}x{height} is past the {most_pixels} pixel limit"
            )));
        }
    } else if DEFAULT_SIDE > most
        || u32::from(DEFAULT_SIDE) * u32::from(DEFAULT_SIDE) > most_pixels
    {
        return Err(Refused::request(format!(
            "the default size {DEFAULT_SIDE}x{DEFAULT_SIDE} does not fit this model's limits of {most} a side and {most_pixels} pixels: send a smaller size"
        )));
    }
    if let Some(v) = raw.get("response_format") {
        let name = py_strip(v.as_str().unwrap_or(""));
        if !name.eq_ignore_ascii_case("b64_json") {
            return Err(Refused::request(
                "response_format must be one of: b64_json",
            ));
        }
    }
    let negative: &str = match raw.get("negative_prompt") {
        None => "",
        Some(Value::String(s)) => s,
        Some(_) => return Err(Refused::request("negative_prompt must be a string")),
    };
    let mut seed: Option<u64> = None;
    if let Some(v) = raw.get("seed") {
        let message = "seed must be an integer from 0 through 18446744073709551615";
        let n = match v {
            Value::Number(n) if n.is_i64() || n.is_u64() => n.as_u64(),
            _ => None,
        };
        let Some(value) = n else {
            return Err(Refused::request(message));
        };
        if value > u64::MAX - (count as u64 - 1) {
            return Err(Refused::request(
                "seed plus n - 1 must fit in an unsigned 64-bit integer",
            ));
        }
        seed = Some(value);
    }
    let mut steps: u32 = DEFAULT_STEPS;
    if let Some(v) = raw.get("steps") {
        let Some(given) = crate::json::int64(v) else {
            return Err(Refused::request("steps must be an integer"));
        };
        let steps_most = MAX_STEPS.min(cap.max_steps);
        if given < 1 || given > i64::from(steps_most) {
            return Err(Refused::request(format!(
                "steps must be from 1 to {steps_most}"
            )));
        }
        steps = given as u32;
    }
    let mut stream = false;
    if let Some(v) = raw.get("stream") {
        let Some(b) = v.as_bool() else {
            return Err(Refused::request("stream must be a boolean"));
        };
        stream = b;
    }
    if stream && !cap.progress {
        return Err(Refused::request(
            "stream is not supported: this image engine does not report step progress",
        ));
    }
    let mut interval: u32 = 0;
    if let Some(v) = raw.get("preview_interval") {
        if !stream {
            return Err(Refused::request("preview_interval requires stream: true"));
        }
        let Some(n) = crate::json::int64(v) else {
            return Err(Refused::request(
                "preview_interval must be an integer from 1 through steps",
            ));
        };
        if n < 1 || n > i64::from(steps) {
            return Err(Refused::request(
                "preview_interval must be an integer from 1 through steps",
            ));
        }
        if !cap.previews {
            return Err(Refused::request(
                "preview_interval is not supported by this image engine",
            ));
        }
        interval = n as u32;
    }
    let mut guidance: f32 = DEFAULT_GUIDANCE;
    if let Some(v) = raw.get("guidance") {
        let Some(given) = crate::json::float64(v) else {
            return Err(Refused::request("guidance must be a number"));
        };
        if !given.is_finite() || given < 1.0 || given > f32::MAX as f64 {
            return Err(Refused::request(
                "guidance must be a finite number from 1",
            ));
        }
        guidance = given as f32;
    }
    let Some(asked) = crate::json::str_field(raw, "prompt") else {
        return Err(Refused::request("prompt must be a non-empty string"));
    };
    let prompt = py_strip(asked);
    if prompt.is_empty() {
        return Err(Refused::request("prompt must be a non-empty string"));
    }
    if prompt.len() > MAX_PROMPT_BYTES {
        return Err(Refused::request(format!(
            "prompt must be at most {MAX_PROMPT_BYTES} bytes"
        )));
    }
    let prompt_ids = encode(prompt)?;
    if prompt_ids.len() > cap.max_prompt_tokens as usize {
        return Err(Refused::request(format!(
            "a prompt of {} tokens exceeds the maximum allowed length of {} tokens",
            prompt_ids.len(),
            cap.max_prompt_tokens
        )));
    }
    // the negative prompt is a second prompt, so it gets the prompt's limits
    // and the prompt's sentences
    let excluded = py_strip(negative);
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
    if negative_ids.len() > cap.max_prompt_tokens as usize {
        return Err(Refused::request(format!(
            "a prompt of {} tokens exceeds the maximum allowed length of {} tokens",
            negative_ids.len(),
            cap.max_prompt_tokens
        )));
    }
    let mut seeds = [0u64; 4];
    for (index, slot) in seeds.iter_mut().enumerate().take(count as usize) {
        *slot = seed.unwrap_or(DEFAULT_SEED) + index as u64;
    }
    let loras = loras_of(cap, raw)?;
    Ok(Plan {
        prompt: prompt_ids,
        negative: negative_ids,
        width,
        height,
        steps,
        guidance,
        seeds,
        count: count as u8,
        stream,
        preview_interval: interval,
        loras,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host_caps() -> ImageInfo {
        ImageInfo {
            max_side: 1536,
            max_pixels: 1_572_864,
            max_steps: 200,
            max_prompt_tokens: 4096,
            progress: false,
            previews: false,
            loras: false,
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

    /// Upstream: `images_generations_test.zig:259  test "each refusal is a 400
    /// invalid_request_error that names the field or the limit"` (all cases
    /// reach the validation before the engine).
    #[test]
    fn each_refusal_names_the_field_or_the_limit() {
        let ids = vec!["m".to_string()];
        let cfg = config(&ids);
        let cap = host_caps();
        let cases: [(&str, &str); 17] = [
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"n\":5}", "n must be from 1 to 4"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"n\":0}", "n must be from 1 to 4"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"size\":\"1000x1024\"}", "size 1000 must be a positive multiple of 16"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"size\":\"2048x2048\"}", "size 2048 is past the 1536 limit a side"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"size\":\"1552x1024\"}", "size 1552 is past the 1536 limit a side"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"size\":\"1536x1040\"}", "size 1536x1040 is past the 1572864 pixel limit"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"response_format\":\"url\"}", "response_format must be one of: b64_json"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"steps\":0}", "steps must be from 1 to 200"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"steps\":201}", "steps must be from 1 to 200"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"guidance\":0.5}", "guidance must be a finite number from 1"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"guidance\":1e300}", "guidance must be a finite number from 1"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"quality\":\"high\"}", "quality is not supported by this model"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"style\":\"none\"}", "style is not supported by this model"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"user\":\"u1\"}", "user is not supported by this model"),
            ("{\"model\":\"m\",\"prompt\":\"hi\",\"top_p\":0.9}", "unknown images request field: top_p"),
            ("{\"model\":\"m\",\"prompt\":\"\"}", "prompt must be a non-empty string"),
            ("{\"model\":\"other\",\"prompt\":\"hi\"}", "model 'other' is not served here: send m"),
        ];
        for (body, want) in cases {
            let raw: Value = serde_json::from_str(body).unwrap();
            let err = prepare(&cfg, &cap, &raw, &byte_encode, ByteLimits::default()).unwrap_err();
            assert_eq!(err.message, want, "{body}");
        }
    }

    /// Upstream: `images_generations_test.zig:19  test "an accepted request
    /// reaches the engine once..."` and the defaults test — the plan half.
    #[test]
    fn accepted_requests_produce_the_engines_exact_fields_and_defaults() {
        let ids = vec!["m".to_string()];
        let cfg = config(&ids);
        let cap = host_caps();
        let raw: Value = serde_json::from_str(
            "{\"model\":\"m\",\"prompt\":\"hi\",\"negative_prompt\":\"fog\",\"size\":\"1024x1024\",\"steps\":8,\"guidance\":2,\"seed\":7}",
        )
        .unwrap();
        let plan = prepare(&cfg, &cap, &raw, &byte_encode, ByteLimits::default()).unwrap();
        assert_eq!(plan.prompt, vec!['h' as u32, 'i' as u32]);
        assert_eq!(plan.negative, vec!['f' as u32, 'o' as u32, 'g' as u32]);
        assert_eq!((plan.width, plan.height, plan.steps, plan.guidance), (1024, 1024, 8, 2.0));
        assert_eq!(plan.seeds[0], 7);
        assert_eq!(plan.count, 1);
        assert_eq!(plan.loras.len(), 0);
        let raw: Value = serde_json::from_str("{\"model\":\"m\",\"prompt\":\"hi\"}").unwrap();
        let plan = prepare(&cfg, &cap, &raw, &byte_encode, ByteLimits::default()).unwrap();
        assert_eq!(plan.seeds[0], 42);
        assert_eq!(plan.steps, 50);
        assert_eq!(plan.guidance, 3.0);
        assert_eq!((plan.width, plan.height), (1024, 1024));
    }

    /// Upstream: `images_generations_test.zig:101  test "loras reach the engine
    /// in the sent order at their scales"`.
    #[test]
    fn loras_reach_the_plan_in_order_at_their_scales_and_plain_requests_send_none() {
        let ids = vec!["m".to_string()];
        let cfg = config(&ids);
        let mut cap = host_caps();
        cap.loras = true;
        let raw: Value = serde_json::from_str(
            "{\"model\":\"m\",\"prompt\":\"hi\",\"loras\":[\"default\",{\"name\":\"negative\",\"scale\":-0.5},{\"name\":\"zero\",\"scale\":0}]}",
        )
        .unwrap();
        let plan = prepare(&cfg, &cap, &raw, &byte_encode, ByteLimits::default()).unwrap();
        assert_eq!(plan.loras.len(), 3);
        assert_eq!(plan.loras[0].name, "default");
        assert_eq!(plan.loras[0].scale, 1.0);
        assert_eq!(plan.loras[1].name, "negative");
        assert_eq!(plan.loras[1].scale, -0.5);
        assert_eq!(plan.loras[2].scale, 0.0);
        let raw: Value = serde_json::from_str("{\"model\":\"m\",\"prompt\":\"hi\"}").unwrap();
        let plan = prepare(&cfg, &cap, &raw, &byte_encode, ByteLimits::default()).unwrap();
        assert_eq!(plan.loras.len(), 0);
    }

    /// Upstream: `images_generations_test.zig:172` and `:181` and `:194` — the
    /// smaller-host default refusals and prompt byte/token limits.
    #[test]
    fn default_size_and_prompt_limits_refuse_by_name() {
        let ids = vec!["m".to_string()];
        let cfg = config(&ids);
        let small = ImageInfo {
            max_side: 768,
            max_pixels: 589_824,
            max_steps: 200,
            max_prompt_tokens: 4096,
            ..host_caps()
        };
        let raw: Value = serde_json::from_str("{\"model\":\"m\",\"prompt\":\"hi\"}").unwrap();
        assert_eq!(
            prepare(&cfg, &small, &raw, &byte_encode, ByteLimits::default())
                .unwrap_err()
                .message,
            "the default size 1024x1024 does not fit this model's limits of 768 a side and 589824 pixels: send a smaller size"
        );
        let raw: Value = serde_json::from_str("{\"model\":\"m\",\"prompt\":\"hi\",\"size\":\"768x768\"}").unwrap();
        assert_eq!(
            prepare(&cfg, &small, &raw, &byte_encode, ByteLimits::default())
                .unwrap()
                .width,
            768
        );
        let big = "a".repeat(16385);
        let body = format!("{{\"model\":\"m\",\"prompt\":\"{big}\"}}");
        let raw: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            prepare(&cfg, &host_caps(), &raw, &byte_encode, ByteLimits::default())
                .unwrap_err()
                .message,
            "prompt must be at most 16384 bytes"
        );
        let negative = format!("{{\"model\":\"m\",\"prompt\":\"hi\",\"negative_prompt\":\"{big}\"}}");
        let raw: Value = serde_json::from_str(&negative).unwrap();
        assert_eq!(
            prepare(&cfg, &host_caps(), &raw, &byte_encode, ByteLimits::default())
                .unwrap_err()
                .message,
            "prompt must be at most 16384 bytes"
        );
        let long = "a".repeat(5000);
        let body = format!("{{\"model\":\"m\",\"prompt\":\"hi\",\"negative_prompt\":\"{long}\"}}");
        let raw: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            prepare(&cfg, &host_caps(), &raw, &byte_encode, ByteLimits::default())
                .unwrap_err()
                .message,
            "a prompt of 5000 tokens exceeds the maximum allowed length of 4096 tokens"
        );
        // seed rollover refuses before submission
        let raw: Value = serde_json::from_str(
            "{\"model\":\"m\",\"prompt\":\"hi\",\"n\":2,\"seed\":18446744073709551615}",
        )
        .unwrap();
        assert!(prepare(&cfg, &host_caps(), &raw, &byte_encode, ByteLimits::default())
            .unwrap_err()
            .message
            .contains("seed plus n - 1"));
        // stream needs the progress capability; preview_interval needs stream
        let raw: Value = serde_json::from_str("{\"model\":\"m\",\"prompt\":\"hi\",\"stream\":true}").unwrap();
        assert_eq!(
            prepare(&cfg, &host_caps(), &raw, &byte_encode, ByteLimits::default())
                .unwrap_err()
                .message,
            "stream is not supported: this image engine does not report step progress"
        );
        let mut progress = host_caps();
        progress.progress = true;
        progress.previews = true;
        let raw: Value = serde_json::from_str("{\"model\":\"m\",\"prompt\":\"hi\",\"stream\":true,\"preview_interval\":2,\"steps\":5}").unwrap();
        let plan = prepare(&cfg, &progress, &raw, &byte_encode, ByteLimits::default()).unwrap();
        assert!(plan.stream);
        assert_eq!(plan.preview_interval, 2);
        let raw: Value = serde_json::from_str("{\"model\":\"m\",\"prompt\":\"hi\",\"preview_interval\":2}").unwrap();
        assert_eq!(
            prepare(&cfg, &progress, &raw, &byte_encode, ByteLimits::default())
                .unwrap_err()
                .message,
            "preview_interval requires stream: true"
        );
    }
}
