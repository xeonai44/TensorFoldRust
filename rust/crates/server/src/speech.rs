//! Speech route constants shared by discovery and validation.
//!
//! Port of `zig/src/server/speech.zig`'s constants (600 lines); the full route
//! validation helpers land beside these below.

/// `MAX_SPEECH_INPUT_CHARS`: the most characters (code points) one input may hold.
///
/// Upstream: `max_input_chars` (speech.zig:37).
pub const MAX_INPUT_CHARS: u32 = 4096;

use crate::audio_out::Format;
use crate::drama_allow;
use crate::errors::{self, Refused};
use crate::reply_text;
use crate::speech_sampling;
use serde_json::Value;

/// The request fields served: the OpenAI ones (`speaker` is `voice`'s alias);
/// `stream*` are checked apart.
///
/// Upstream: `served_fields` (speech.zig:41).
pub const SERVED_FIELDS: [&str; 5] = ["model", "input", "voice", "speaker", "response_format"];

/// A voice as codes the caller encoded: frames of ten codec codes, a ZONOS3
/// reference prefix in place of `voice`.
///
/// Upstream: `zonos_codes` (speech.zig:44).
pub const ZONOS_CODES: &str = "speaker_reference_codes";
/// A voice as a clip: a WAV file in base64, which a ZONOS3 engine encodes;
/// other models refuse it.
///
/// Upstream: `zonos_clip` (speech.zig:46).
pub const ZONOS_CLIP: &str = "ref_audio";

/// The rest of the speech protocol's fields: synthesis modifiers and
/// references this route does not honor.
///
/// Upstream: `modifier_fields` (speech.zig:49).
pub const MODIFIER_FIELDS: [&str; 15] = [
    "task_type",
    "language",
    "instructions",
    "ref_audio",
    "ref_text",
    "references",
    "x_vector_only_mode",
    "stream_codec_output",
    "suppress_bootstrap_silence",
    "token_count",
    "duration_tokens",
    "initial_codec_chunk_frames",
    "max_new_tokens",
    "repetition_penalty",
    "stage_params",
];

/// Upstream: `Takes` (speech.zig:85).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Takes {
    pub inline_voices: bool,
    pub zonos: bool,
}

fn listed(names: &[&str], key: &str) -> bool {
    names.contains(&key)
}

/// Refuses what this route would drop: unknown fields, set modifiers,
/// non-strings, a bad `stream`/`stream_format`.
///
/// Upstream: `checkFields` (speech.zig:88).
pub fn check_fields(body: &Value, takes: Takes) -> Result<(), Refused> {
    let Some(obj) = body.as_object() else {
        return Ok(());
    };
    for (key, value) in obj {
        if listed(&SERVED_FIELDS, key) {
            if value.is_object() && takes.inline_voices && key == "voice" {
                continue; // an attested voice object
            }
            if !value.is_string() {
                return Err(Refused::request(format!("{key} must be a string")));
            }
        } else if key == "stream" {
            if !value.is_boolean() && !value.is_null() {
                return Err(Refused::request("stream must be a boolean"));
            }
        } else if key == "stream_format" {
            if value.is_null() || value.as_str() == Some("audio") {
                continue;
            }
            if value.as_str() == Some("sse") {
                return Err(Refused::request(
                    "stream_format sse is not supported by this model",
                ));
            }
            return Err(Refused::request(
                "stream_format must be one of: audio, sse",
            ));
        } else if key == "sample_rate" || key == "channels" {
            continue; // checked with the format and stream in prepare
        } else if key == "speed" {
            continue; // checked with the flag and stream in prepare
        } else if speech_sampling::is_field(key)
            || (takes.zonos && (key == ZONOS_CODES || key == ZONOS_CLIP))
        {
            continue; // validated together before building the prompt
        } else if listed(&MODIFIER_FIELDS, key) {
            if !value.is_null() {
                return Err(Refused::request(format!(
                    "{key} is not supported by this model"
                )));
            }
        } else {
            return Err(Refused::request(format!(
                "unknown speech request field: {key}"
            )));
        }
    }
    Ok(())
}

/// `response_format.strip().lower()`: WAV at 16 or 24 bits or float, raw
/// 16-bit PCM, or FLAC.
///
/// Upstream: `responseFormat` (speech.zig:124).
pub fn response_format(value: &str) -> Result<Format, Refused> {
    let name = reply_text::py_strip(value);
    for f in [
        Format::Flac,
        Format::Pcm,
        Format::Wav,
        Format::Wav24,
        Format::Wav32f,
    ] {
        let tag = match f {
            Format::Wav => "wav",
            Format::Wav24 => "wav24",
            Format::Wav32f => "wav32f",
            Format::Pcm => "pcm",
            Format::Flac => "flac",
        };
        if name.eq_ignore_ascii_case(tag) {
            return Ok(f);
        }
    }
    for codec in ["mp3", "opus", "aac"] {
        if name.eq_ignore_ascii_case(codec) {
            return Err(Refused::request(format!(
                "response_format {codec} is not supported: use flac, pcm, wav, wav24 or wav32f"
            )));
        }
    }
    Err(Refused::request(
        "response_format must be one of: flac, pcm, wav, wav24, wav32f",
    ))
}

/// The list of sample rates, as the refusal names it.
fn rate_list() -> String {
    crate::audio_out::RATES
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// `sample_rate` (one of audio_out.rates) and `channels` (1 or 2); a stream
/// takes only the model's rate, mono.
///
/// Upstream: `output` (speech.zig:139).
pub fn output(
    raw: &Value,
    sp: &tensorfold_engine::SpeechInfo,
    stream: bool,
) -> Result<(u32, u8), Refused> {
    let mut rate = sp.sample_rate;
    if let Some(value) = crate::json::field(raw, "sample_rate") {
        let asked = crate::json::int64(value).unwrap_or(0);
        match crate::audio_out::RATES.iter().find(|&&r| i64::from(r) == asked) {
            Some(&r) => rate = r,
            None => {
                return Err(Refused::request(format!(
                    "sample_rate must be one of: {}",
                    rate_list()
                )));
            }
        }
    }
    let mut channels: u8 = 1;
    if let Some(value) = crate::json::field(raw, "channels") {
        let asked = crate::json::int64(value).unwrap_or(0);
        if asked != 1 && asked != 2 {
            return Err(Refused::request("channels must be 1 or 2"));
        }
        channels = asked as u8;
    }
    if stream && (rate != sp.sample_rate || channels != 1) {
        return Err(Refused::request(
            "stream=true requires the model's sample_rate and channels 1",
        ));
    }
    Ok((rate, channels))
}

/// `speed`: absent, null or 1 leaves the take as synthesized; 0.25 to 4 needs
/// `--speech-speed` and a whole reply.
///
/// Upstream: `speedOf` (speech.zig:228).
pub fn speed_of(
    speech_speed_flag: bool,
    value: Option<&Value>,
    stream: bool,
) -> Result<f64, Refused> {
    let Some(value) = value else {
        return Ok(1.0);
    };
    if value.is_null() {
        return Ok(1.0);
    }
    let speed = match value {
        Value::Number(n) => n.as_f64().unwrap_or(0.0),
        _ => 0.0,
    };
    if !(crate::speech_tempo::MIN_SPEED..=crate::speech_tempo::MAX_SPEED).contains(&speed) {
        return Err(Refused::request("speed must be a number from 0.25 to 4"));
    }
    if speed == 1.0 {
        return Ok(1.0);
    }
    if !speech_speed_flag {
        return Err(Refused::request(
            "speed other than 1 needs the server's --speech-speed flag",
        ));
    }
    if stream {
        return Err(Refused::request("stream=true requires speed 1"));
    }
    Ok(speed)
}

/// The input filtered by the delivery policy and checked against the route's
/// character and emptiness rules.
///
/// Upstream: `prepare`'s input checks (speech.zig:180).
pub fn input_of(
    policy: Option<&drama_allow::Policy>,
    raw: &Value,
) -> Result<String, Refused> {
    let Some(text) = crate::json::str_field(raw, "input") else {
        return Err(Refused::request("input must be a non-empty string"));
    };
    let input = drama_allow::filter(policy, text).into_owned();
    if reply_text::py_strip(&input).is_empty() {
        return Err(Refused::request("input must be a non-empty string"));
    }
    if input.chars().count() > MAX_INPUT_CHARS as usize {
        return Err(Refused::request(format!(
            "input must be at most {MAX_INPUT_CHARS} characters"
        )));
    }
    Ok(input)
}

/// The refusal envelope for the speech route.
///
/// Upstream: `speech.zig`'s `send` uses `openai.errorBody(..., null)`.
pub fn error_body(refused: &Refused) -> Value {
    errors::wrap_error(errors::error_body(refused, "input"))
}

/// Upstream: `wav_header_len` (speech.zig:445).
pub const WAV_HEADER_LEN: usize = 44;

/// A canonical 44-byte RIFF/WAVE header for mono 16-bit PCM of `data_bytes`
/// bytes.
///
/// Upstream: `wavHeader` (speech.zig:447).
pub fn wav_header(sample_rate: u32, data_bytes: u32) -> [u8; WAV_HEADER_LEN] {
    crate::audio_out::wav_header(sample_rate, 1, 16, false, data_bytes)
}

/// A non-finite sample was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonFinite;

/// The reference's `(clip(x, -1, 1) * 32767)` as PCM16LE; the returned bytes
/// are the quantized copy of `pcm` (Rust borrows the float buffer safely;
/// Zig's in-place byte view becomes an owned buffer).
///
/// Upstream: `quantizeInPlace` (speech.zig:459).
pub fn quantize_in_place(pcm: &[f32]) -> Result<Vec<u8>, NonFinite> {
    let mut bytes = Vec::with_capacity(pcm.len() * 2);
    for &x in pcm {
        if !x.is_finite() {
            return Err(NonFinite);
        }
        let q: i16 = (x.clamp(-1.0, 1.0) * 32767.0) as i16;
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyrepr;
    use serde_json::json;

    /// Upstream: `speech.zig:264  test "fields: a ZONOS3 server takes a clip
    /// and reference codes, any other refuses both as before"`.
    #[test]
    fn zonos_fields_are_taken_only_by_zonos_servers() {
        let body = json!({"model": "m", "input": "hi", "ref_audio": "UklGRg==", "speaker_reference_codes": [[1]]});
        assert_eq!(
            check_fields(
                &body,
                Takes {
                    inline_voices: false,
                    zonos: true
                }
            ),
            Ok(())
        );
        let err = check_fields(&body, Takes::default()).unwrap_err();
        assert_eq!(err.message, "ref_audio is not supported by this model");
        let codes = json!({"model": "m", "input": "hi", "speaker_reference_codes": [[1]]});
        let err = check_fields(&codes, Takes::default()).unwrap_err();
        assert_eq!(
            err.message,
            "unknown speech request field: speaker_reference_codes"
        );
    }

    /// Upstream: `speech.zig:281  test "fields: unknown ones are refused even
    /// when null, modifiers when set"`.
    #[test]
    fn unknown_fields_are_refused_and_modifiers_when_set() {
        let cases: [(&str, &str); 12] = [
            (r#"{"model": "m", "input": "hi", "voice": "default", "response_format": "wav", "speed": null, "references": null}"#, ""),
            (r#"{"model": "m", "input": "hi", "stream_audio": null}"#, "unknown speech request field: stream_audio"),
            (r#"{"model": "m", "input": "hi", "speed": 1.0}"#, ""),
            (r#"{"model": "m", "input": "hi", "stream": false, "stream_format": "audio"}"#, ""),
            (r#"{"model": "m", "input": "hi", "stream": null, "stream_format": null}"#, ""),
            (r#"{"model": "m", "input": "hi", "stream": "yes"}"#, "stream must be a boolean"),
            (r#"{"model": "m", "input": "hi", "stream_format": "sse"}"#, "stream_format sse is not supported by this model"),
            (r#"{"model": "m", "input": "hi", "stream_format": "mp3"}"#, "stream_format must be one of: audio, sse"),
            (r#"{"model": "m", "input": "hi", "ref_audio": "x.wav"}"#, "ref_audio is not supported by this model"),
            (r#"{"model": "m", "input": 3}"#, "input must be a string"),
            (r#"{"model": null, "input": "hi"}"#, "model must be a string"),
            (r#"{"model": "m", "input": "hi", "voice": null}"#, "voice must be a string"),
        ];
        for (body, want) in cases {
            let body: Value = serde_json::from_str(body).unwrap();
            let got = check_fields(&body, Takes::default());
            if want.is_empty() {
                assert_eq!(got, Ok(()), "{body}");
            } else {
                assert_eq!(got.unwrap_err().message, want, "{body}");
            }
        }
    }

    /// Upstream: `speech.zig:310  test "response_format names a WAV depth, PCM
    /// or FLAC, stripped and case-folded as Python does"`.
    #[test]
    fn response_format_names_wav_depth_pcm_or_flac() {
        assert_eq!(response_format(" WAV\n"), Ok(Format::Wav));
        assert_eq!(response_format("\u{3000}Pcm\x1c"), Ok(Format::Pcm));
        assert_eq!(response_format("Wav24"), Ok(Format::Wav24));
        assert_eq!(response_format(" wav32f"), Ok(Format::Wav32f));
        assert_eq!(response_format("FLAC "), Ok(Format::Flac));
        for bad in ["", "wave", "pcm16", "wav_24", "f32"] {
            assert_eq!(
                response_format(bad).unwrap_err().message,
                "response_format must be one of: flac, pcm, wav, wav24, wav32f"
            );
        }
        assert_eq!(
            response_format(" Opus").unwrap_err().message,
            "response_format opus is not supported: use flac, pcm, wav, wav24 or wav32f"
        );
    }

    /// Upstream: `speech.zig:326  test "allowed controls filters before speech
    /// input validation"`.
    #[test]
    fn allowed_controls_filter_before_input_validation() {
        let long = "x".repeat(MAX_INPUT_CHARS as usize + 1);
        let body: Value = serde_json::from_str(&format!("{{\"model\":\"m\",\"input\":\"[{long}]\"}}")).unwrap();
        let policy = drama_allow::parse("").unwrap();
        assert_eq!(
            input_of(Some(&policy), &body).unwrap_err().message,
            "input must be at most 4096 characters"
        );
        let controls: Value = json!({"model": "m", "input": "[sighs]"});
        assert_eq!(
            input_of(Some(&policy), &controls).unwrap_err().message,
            "input must be a non-empty string"
        );
        assert_eq!(
            input_of(None, &body).unwrap_err().message,
            "input must be at most 4096 characters"
        );
        assert_eq!(
            input_of(Some(&policy), &json!({"input": "hi [sighs]"})).unwrap(),
            "hi "
        );
    }

    /// Upstream: `speech.zig:339` — output/speed checks (port-added coverage of
    /// the route's pure helpers).
    #[test]
    fn output_and_speed_follow_the_route_rules() {
        let sp = tensorfold_engine::SpeechInfo {
            sample_rate: 44100,
            frame_length: 2048,
            max_frames: 1024,
            max_prompt_tokens: 4096,
        };
        assert_eq!(output(&json!({}), &sp, false), Ok((44100, 1)));
        assert_eq!(output(&json!({"sample_rate": 22050, "channels": 2}), &sp, false), Ok((22050, 2)));
        assert!(output(&json!({"sample_rate": 12345}), &sp, false).is_err());
        assert!(output(&json!({"channels": 3}), &sp, false).is_err());
        assert!(output(&json!({"sample_rate": 22050}), &sp, true).is_err());
        assert_eq!(speed_of(false, None, false), Ok(1.0));
        assert_eq!(speed_of(false, Some(&json!(null)), false), Ok(1.0));
        assert_eq!(speed_of(false, Some(&json!(1)), false), Ok(1.0));
        assert_eq!(
            speed_of(false, Some(&json!(0.5)), false).unwrap_err().message,
            "speed other than 1 needs the server's --speech-speed flag"
        );
        assert_eq!(speed_of(true, Some(&json!(0.5)), false), Ok(0.5));
        assert_eq!(
            speed_of(true, Some(&json!(0.5)), true).unwrap_err().message,
            "stream=true requires speed 1"
        );
        assert_eq!(
            speed_of(true, Some(&json!(0.2)), false).unwrap_err().message,
            "speed must be a number from 0.25 to 4"
        );
    }

    /// Upstream: `speech_audio_test.zig:5  test "quantization clips,
    /// truncates toward zero and stays in place"` and the header test.
    #[test]
    fn quantization_clips_truncates_and_the_header_describes_mono_16_bit() {
        let pcm = [0.0f32, 1.0, -1.0, 1.5, -7.0, 0.5, -0.5, 0.25, 1e-6, -1e-6];
        let want: [i16; 10] = [0, 32767, -32767, 32767, -32767, 16383, -16383, 8191, 0, 0];
        let bytes = quantize_in_place(&pcm).unwrap();
        assert_eq!(bytes.len(), 2 * want.len());
        for (i, w) in want.iter().enumerate() {
            assert_eq!(i16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]), *w);
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(quantize_in_place(&[0.1, bad, 0.2]), Err(NonFinite));
        }
        let h = wav_header(44100, 4096);
        assert_eq!(&h[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes([h[4], h[5], h[6], h[7]]), 36 + 4096);
        assert_eq!(&h[8..16], b"WAVEfmt ");
        assert_eq!(u16::from_le_bytes([h[20], h[21]]), 1);
        assert_eq!(u16::from_le_bytes([h[22], h[23]]), 1);
        assert_eq!(u32::from_le_bytes([h[24], h[25], h[26], h[27]]), 44100);
        assert_eq!(u32::from_le_bytes([h[28], h[29], h[30], h[31]]), 88200);
        assert_eq!(u16::from_le_bytes([h[32], h[33]]), 2);
        assert_eq!(u16::from_le_bytes([h[34], h[35]]), 16);
        assert_eq!(&h[36..40], b"data");
        assert_eq!(u32::from_le_bytes([h[40], h[41], h[42], h[43]]), 4096);
    }

    /// Port-added: `pyrepr` is used by the model refusal.
    #[test]
    fn repr_of_a_model_name_matches_python() {
        assert_eq!(pyrepr::repr(&json!("it's")), "'it\\'s'");
    }
}
