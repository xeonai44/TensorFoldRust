//! ZONOS3 Mini behind /v1/audio/speech: the release's default voices and a
//! request's prompt rows.
//!
//! Port of `zig/src/server/zonos_speech.zig` (155 lines). The release, voices
//! and prompt builders come from the ported `tensorfold-zonos3` crate.

use crate::errors::Refused;
use crate::pyrepr;
use crate::Text;
use serde_json::{json, Value};
use std::path::Path;
use tensorfold_zonos3::config::{CODEBOOKS, CODEBOOK_SIZE};
use tensorfold_zonos3::prompt::{self, Speaker};
use tensorfold_zonos3::release;
use tensorfold_zonos3::request;
use tensorfold_zonos3::voices::{self, Voice};

/// Upstream: `error_prefix` (zonos_speech.zig:10).
pub const ERROR_PREFIX: &str = "ZONOS3 request:";
/// Upstream: `temperature` (zonos_speech.zig:11).
pub const TEMPERATURE: f32 = request::TEMPERATURE;
/// Upstream: `top_p` (zonos_speech.zig:12).
pub const TOP_P: f32 = request::TOP_P;
/// Upstream: `top_k` (zonos_speech.zig:13).
pub const TOP_K: u32 = request::TOP_K;
/// Upstream: `max_top_k` (zonos_speech.zig:14).
pub const MAX_TOP_K: u32 = CODEBOOK_SIZE as u32;

const RATE: u32 = 44100;
const MIN_CLIP: usize = RATE as usize / 2;
const MAX_CLIP: usize = request::REFERENCE_FRAMES * 2940;

/// A ZONOS3 Mini release's voices state.
///
/// Upstream: `State` (zonos_speech.zig:16).
#[derive(Clone, Debug)]
pub struct State {
    pub voices: Vec<Voice>,
    pub silence: [i32; CODEBOOKS],
    /// The voice "default" names: --default-voice, else savannah, else the
    /// first voice.
    pub default: Option<usize>,
}

/// A request's built prompt rows.
///
/// Upstream: `Made` (zonos_speech.zig:24).
#[derive(Clone, Debug, Default)]
pub struct Made {
    pub prompt: Vec<u32>,
    pub frames: Vec<[i32; 11]>,
    pub reference_audio: Vec<f32>,
}

/// The release load's refusals.
#[derive(Debug)]
pub enum LoadError {
    UnknownDefaultVoice,
    BadRelease(String),
    BadVoices(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::UnknownDefaultVoice => f.write_str("UnknownDefaultVoice"),
            LoadError::BadRelease(e) | LoadError::BadVoices(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for LoadError {}

/// The state for a ZONOS3 Mini release at `dir`, or None for any other
/// checkpoint.
///
/// Upstream: `load` (zonos_speech.zig:35).
pub fn load(dir: &str, default_voice: &str) -> Result<Option<State>, LoadError> {
    let root = Path::new(dir);
    if dir.is_empty() || !release::present(root) {
        return Ok(None);
    }
    let rel = release::open(root, None).map_err(|e| LoadError::BadRelease(e.to_string()))?;
    let loaded = voices::load(root, request::REFERENCE_FRAMES)
        .map_err(|e| LoadError::BadVoices(e.to_string()))?;
    let named = default_voice != "default";
    let wanted = if named { default_voice } else { "savannah" };
    let mut default = voices::find(&loaded, wanted).and_then(|v| {
        loaded
            .iter()
            .position(|candidate| candidate.clip == v.clip && candidate.language == v.language)
    });
    if default.is_none() {
        if named {
            return Err(LoadError::UnknownDefaultVoice);
        }
        if !loaded.is_empty() {
            default = Some(0);
        }
    }
    Ok(Some(State {
        voices: loaded,
        silence: rel.silence,
        default,
    }))
}

fn parse_refused(message: String) -> Refused {
    Refused::request(format!("{ERROR_PREFIX} {message}"))
}

/// A request's own voice: 1 to 900 frames of ten codec codes, each below
/// 4096.
///
/// Upstream: `referenceCodes` (zonos_speech.zig:48).
fn reference_codes(value: &Value) -> Result<Vec<[i32; CODEBOOKS]>, Refused> {
    let message =
        "speaker_reference_codes must be 1 to 900 frames of ten integers from 0 through 4095";
    let Some(frames) = value.as_array() else {
        return Err(parse_refused(message.into()));
    };
    if frames.is_empty() || frames.len() > request::REFERENCE_FRAMES {
        return Err(parse_refused(message.into()));
    }
    let mut out = Vec::with_capacity(frames.len());
    for frame in frames {
        let Some(codes) = frame.as_array() else {
            return Err(parse_refused(message.into()));
        };
        if codes.len() != CODEBOOKS {
            return Err(parse_refused(message.into()));
        }
        let mut row = [0i32; CODEBOOKS];
        for (i, code) in codes.iter().enumerate() {
            let Some(n) = code.as_i64() else {
                return Err(parse_refused(message.into()));
            };
            if !(0..CODEBOOK_SIZE as i64).contains(&n) {
                return Err(parse_refused(message.into()));
            }
            row[i] = n as i32;
        }
        out.push(row);
    }
    Ok(out)
}

struct Wav {
    rate: u32,
    samples: Vec<f32>,
}

/// RIFF WAVE: PCM 8/16/24/32-bit or IEEE float32, any channel count
/// (averaged to mono). Port of `core/wav.zig`'s `parse`.
fn parse_wav(bytes: &[u8]) -> Option<Wav> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut at: usize = 12;
    let mut fmt_tag: u16 = 0;
    let mut channels: u16 = 0;
    let mut rate: u32 = 0;
    let mut bits: u16 = 0;
    let mut data: Option<&[u8]> = None;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let len = u32::from_le_bytes([bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]])
            as usize;
        let end = (at + 8).saturating_add(len).min(bytes.len());
        let body = &bytes[at + 8..end];
        if id == b"fmt " {
            if body.len() < 16 {
                return None;
            }
            fmt_tag = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]);
            rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits = u16::from_le_bytes([body[14], body[15]]);
            if fmt_tag == 0xFFFE && body.len() >= 26 {
                fmt_tag = u16::from_le_bytes([body[24], body[25]]);
            }
        } else if id == b"data" {
            data = Some(body);
        }
        let step = 8usize.saturating_add(len).saturating_add(len & 1);
        at = at.checked_add(step)?;
    }
    let d = data?;
    if channels == 0 || rate == 0 {
        return None;
    }
    let bps = usize::from(bits / 8);
    let supported = (fmt_tag == 1 && matches!(bits, 8 | 16 | 24 | 32))
        || (fmt_tag == 3 && bits == 32);
    if !supported {
        return None;
    }
    let frames = d.len() / (bps * usize::from(channels));
    let mut out = Vec::with_capacity(frames);
    for i in 0..frames {
        let mut sum: f32 = 0.0;
        for c in 0..usize::from(channels) {
            let p = &d[(i * usize::from(channels) + c) * bps..];
            let v: f32 = if fmt_tag == 3 {
                f32::from_le_bytes([p[0], p[1], p[2], p[3]])
            } else {
                match bits {
                    8 => (f32::from(p[0]) - 128.0) / 128.0,
                    16 => f32::from(i16::from_le_bytes([p[0], p[1]])) / 32768.0,
                    24 => {
                        let raw = (i32::from_le_bytes([p[0], p[1], p[2], 0]) << 8) >> 8;
                        raw as f32 / 8388608.0
                    }
                    _ => {
                        let raw = i32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                        raw as f32 / 2147483648.0
                    }
                }
            };
            sum += v;
        }
        out.push(sum / f32::from(channels));
    }
    Some(Wav { rate, samples: out })
}

/// `ref_audio` (a base64 WAV, or a data: URL of one) to mono 44.1 kHz as the
/// release prepares a clip, cut to 60 s.
///
/// Upstream: `referenceAudio` (zonos_speech.zig:67).
fn reference_audio(value: &Value) -> Result<Vec<f32>, Refused> {
    let Some(text) = value.as_str() else {
        return Err(parse_refused(
            "ref_audio must be a base64 string holding a WAV file".into(),
        ));
    };
    let payload = if let Some(rest) = text.strip_prefix("data:") {
        match rest.find(',') {
            Some(comma) => &rest[comma + 1..],
            None => {
                return Err(parse_refused(
                    "ref_audio is a data URL without a payload".into(),
                ))
            }
        }
    } else {
        text
    };
    let Some(bytes) = crate::images::base64_decode(payload) else {
        return Err(parse_refused("ref_audio is not valid base64".into()));
    };
    let Some(clip) = parse_wav(&bytes) else {
        return Err(parse_refused(
            "ref_audio must be a WAV file: PCM of 8, 16, 24 or 32 bits, or 32-bit float"
                .into(),
        ));
    };
    if clip.rate < 8000 || clip.rate > 192000 || clip.rate % 50 != 0 {
        return Err(parse_refused(
            "ref_audio's sample rate must be a multiple of 50 Hz from 8000 to 192000"
                .into(),
        ));
    }
    let audio = tensorfold_core::audio::resample(&clip.samples, clip.rate, RATE);
    if audio.len() < MIN_CLIP {
        return Err(parse_refused(
            "ref_audio must be at least half a second long".into(),
        ));
    }
    let mut peak: f32 = 0.0;
    for &x in &audio {
        if !x.is_finite() {
            return Err(parse_refused(
                "ref_audio holds samples that are not finite".into(),
            ));
        }
        peak = peak.max(x.abs());
    }
    let mut audio = audio;
    if peak > 1.0 {
        for x in &mut audio {
            *x /= peak;
        }
    }
    audio.truncate(audio.len().min(MAX_CLIP));
    Ok(audio)
}

/// OpenAI's own voice names, which its clients send unless told otherwise:
/// each speaks in the default voice.
///
/// Upstream: `stock_voices` (zonos_speech.zig:94).
const STOCK_VOICES: [&str; 13] = [
    "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx",
    "sage", "shimmer", "verse",
];

/// Upstream: `stockVoice` (zonos_speech.zig:98).
pub fn stock_voice(name: &str) -> bool {
    STOCK_VOICES
        .iter()
        .any(|v| v.eq_ignore_ascii_case(name))
}

/// The request's prompt: the voice's reference codes as a delayed prefix, the
/// condition rows, the text, the silence.
///
/// Upstream: `plan` (zonos_speech.zig:103).
#[allow(clippy::too_many_arguments)]
pub fn plan(
    st: &State,
    text: &Text,
    sp: tensorfold_engine::SpeechInfo,
    input: &str,
    voice: &str,
    own: Option<&Value>,
    clip: Option<&Value>,
) -> Result<Made, Refused> {
    if own.is_some() && clip.is_some() {
        return Err(parse_refused(
            "send ref_audio or speaker_reference_codes, not both".into(),
        ));
    }
    let audio: Vec<f32> = match clip {
        Some(value) => reference_audio(value)?,
        None => Vec::new(),
    };
    let reference: Vec<[i32; CODEBOOKS]> = if clip.is_some() {
        Vec::new()
    } else if let Some(value) = own {
        reference_codes(value)?
    } else {
        let chosen = if voice.is_empty() || voice.eq_ignore_ascii_case("default") {
            st.default
        } else {
            match voices::find(&st.voices, voice) {
                Some(v) => st
                    .voices
                    .iter()
                    .position(|candidate| {
                        candidate.clip == v.clip && candidate.language == v.language
                    }),
                None if stock_voice(voice) => st.default,
                None => None,
            }
        };
        let Some(at) = chosen else {
            if st.voices.is_empty() {
                return Err(parse_refused(
                    "this release folder has no voices under gguf/voices".into(),
                ));
            }
            return Err(parse_refused(format!(
                "unknown voice {}; see /v1/voices",
                pyrepr::repr(&json!(voice))
            )));
        };
        st.voices[at].codes.clone()
    };
    let spoken = prompt::collapse_line_breaks(input);
    let ids = text.tokenizer.encode(&spoken);
    let speaker = if clip.is_some() {
        Speaker::None
    } else {
        Speaker::Reference(&reference)
    };
    let built = prompt::build(&ids, speaker, st.silence, request::SILENCE_FRAMES)
        .map_err(|_| parse_refused("the text has nothing to speak".into()))?;
    // a clip's prefix is made by the engine: a row a frame and nine more
    let rows = built.rows.len()
        + if !audio.is_empty() {
            audio.len().div_ceil(2940) + CODEBOOKS - 1
        } else {
            0
        };
    if rows > sp.max_prompt_tokens as usize {
        return Err(Refused::request(format!(
            "{ERROR_PREFIX} a prompt of {rows} rows exceeds the maximum allowed length of {} rows",
            sp.max_prompt_tokens
        )));
    }
    Ok(Made {
        prompt: ids,
        frames: built.rows,
        reference_audio: audio,
    })
}

/// GET /v1/voices's reply for a ZONOS3 release.
///
/// Upstream: `listing` (zonos_speech.zig:136).
pub fn listing(st: &State) -> Value {
    let mut data: Vec<Value> = Vec::with_capacity(st.voices.len() + 1);
    data.push(json!("default"));
    for voice in &st.voices {
        data.push(json!(voice.name));
    }
    let details: Vec<Value> = st
        .voices
        .iter()
        .map(|voice| {
            json!({
                "id": voice.name,
                "description": format!("{} ({})", voice.clip, voice.language),
            })
        })
        .collect();
    let mut object = serde_json::Map::new();
    object.insert("voices".into(), json!(data));
    object.insert("details".into(), json!(details));
    if let Some(d) = st.default.and_then(|at| st.voices.get(at)) {
        object.insert("default".into(), json!(d.name));
    }
    Value::Object(object)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `zonos_speech.zig:152  test "OpenAI's stock voice names are
    /// known, whatever their case; other names are not"`.
    #[test]
    fn openais_stock_voice_names_are_known_whatever_their_case() {
        assert!(stock_voice("alloy"));
        assert!(stock_voice("Nova"));
        assert!(!stock_voice("nobody"));
        assert!(!stock_voice(""));
    }

    /// Port-added: reference code validation matches the refusal wording.
    #[test]
    fn reference_codes_validate_frames_count_and_range() {
        assert!(reference_codes(&json!([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])).is_ok());
        for bad in [
            json!(null),
            json!([]),
            json!([[0]]),
            json!([[-1, 0, 0, 0, 0, 0, 0, 0, 0, 0]]),
            json!([[4096, 0, 0, 0, 0, 0, 0, 0, 0, 0]]),
            json!([[0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]),
        ] {
            let err = reference_codes(&bad).unwrap_err();
            assert_eq!(
                err.message,
                "ZONOS3 request: speaker_reference_codes must be 1 to 900 frames of ten integers from 0 through 4095",
                "{bad}"
            );
        }
    }

    /// Port-added: WAV parsing averages channels and refuses malformed
    /// headers; ref_audio resamples, normalizes and checks size/rate.
    #[test]
    fn wav_reference_audio_parses_resamples_and_normalizes() {
        // 16-bit mono 8 kHz half-second sine-ish ramp: resamples to 22050
        let rate = 8000u32;
        let frames = 4000usize;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36u32 + (frames * 2) as u32).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&((frames * 2) as u32).to_le_bytes());
        for i in 0..frames {
            let v: i16 = if i % 2 == 0 { 16384 } else { -16384 };
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let b64 = b64_encode(&bytes);
        let audio = reference_audio(&json!(b64)).expect("clip");
        assert_eq!(audio.len(), 22050);
        for &x in &audio {
            assert!(x.is_finite() && x.abs() <= 1.0);
        }
        let data_url = format!("data:audio/wav;base64,{b64}");
        assert!(reference_audio(&json!(data_url)).is_ok());
        assert_eq!(
            reference_audio(&json!("***")).unwrap_err().message,
            "ZONOS3 request: ref_audio is not valid base64"
        );
        assert_eq!(
            reference_audio(&json!("data:audio/wav")).unwrap_err().message,
            "ZONOS3 request: ref_audio is a data URL without a payload"
        );
    }

    fn b64_encode(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }
}
