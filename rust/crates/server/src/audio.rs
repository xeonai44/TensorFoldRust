//! Audio input (Info.audio): input_audio and audio_url parts to the engine's
//! encoder, each clip's locator to its rows.
//!
//! Port of `zig/src/server/audio.zig` (301 lines). The expanded prompt owns
//! each clip's samples, ready to borrow into the engine's `Audio` rows.

use crate::errors::Refused;
use crate::images;
use crate::image_key;
use crate::json::{self, truthy_field};
use serde_json::{Map, Value};
use tensorfold_engine::{AudioOffer, PreparedAudio};

/// A request body at most when the engine takes audio: an hour of 16-bit
/// 16 kHz WAV (115.2 MB) in base64, and its text.
pub const BODY_LIMIT: usize = 160 << 20;
/// A clip's encoded bytes at most (the body limit bounds them all).
pub const MAX_AUDIO_BYTES: usize = BODY_LIMIT;

/// The audio token: the locator the template writes must be one added token,
/// the one a clip's rows take.
///
/// # Errors
/// The tokenizer does not hold the locator as one token.
pub fn bind_locator(
    offer: &mut AudioOffer<'_>,
    text: &dyn InklingText,
) -> Result<(), &'static str> {
    match text.token_id(offer.locator) {
        Some(id) => {
            offer.audio_token = id;
            Ok(())
        }
        None => Err("InvalidAudioLocator"),
    }
}

/// The token-lookup seam `bindLocator` reads.
pub trait InklingText {
    fn token_id(&self, spelling: &str) -> Option<u32>;
}

impl InklingText for crate::state::Text {
    fn token_id(&self, spelling: &str) -> Option<u32> {
        self.tokenizer.special_token_id(spelling)
    }
}

/// A request's audio prompt: each clip's rows in place of its locator, the
/// clips, and the key the prompt cache matches.
pub struct Expanded {
    pub ids: Vec<u32>,
    pub history_len: usize,
    pub audios: Vec<OwnedAudio>,
    /// one word per row; a clip's rows carry its content hash
    pub cache_key: Vec<u32>,
}

/// A prepared clip's owned samples and placement.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OwnedAudio {
    pub samples: Vec<f32>,
    pub at: u32,
    pub tokens: u32,
    pub hash: u64,
}

/// The type of a normalized audio part:
/// `{"type": "audio_url", "audio_url": {"url": a data URL}}`.
pub const PART_TYPE: &str = "audio_url";

fn field<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.as_object().and_then(|o| o.get(key))
}

/// The `audio_url` part a user's `input_audio` or `audio_url` part becomes; it
/// reads its own output back unchanged.
pub fn part(p: &Value, kind: &str) -> Result<Value, Refused> {
    for k in ["image", "images", "image_url", "input_image", "video", "video_url"] {
        if truthy_field(p, k) {
            return Err(Refused::request("audio parts cannot contain other media"));
        }
    }
    let url = if kind == "input_audio" {
        input_audio_url(p)?
    } else {
        audio_url(p)?
    };
    let mut inner = Map::new();
    inner.insert("url".into(), Value::String(url));
    let mut out = Map::new();
    out.insert("type".into(), Value::String(PART_TYPE.into()));
    out.insert(PART_TYPE.into(), Value::Object(inner));
    Ok(Value::Object(out))
}

/// OpenAI's `{"input_audio": {"data": base64, "format": "wav"}}` as a base64
/// WAV data URL.
fn input_audio_url(p: &Value) -> Result<String, Refused> {
    let Some(ia) = field(p, "input_audio") else {
        return Err(Refused::request(
            "an input_audio content part must contain input_audio",
        ));
    };
    let Some(iao) = ia.as_object() else {
        return Err(Refused::request(
            "input_audio must be an object with data and format",
        ));
    };
    let Some(data) = iao.get("data").and_then(Value::as_str) else {
        return Err(Refused::request(
            "input_audio must contain a base64 data string",
        ));
    };
    if data.is_empty() {
        return Err(Refused::request(
            "input_audio must contain a base64 data string",
        ));
    }
    if let Some(f) = iao.get("format") {
        if f.as_str().is_none_or(|s| !s.eq_ignore_ascii_case("wav")) {
            return Err(Refused::request(
                "input_audio format must be wav; this server decodes WAV files only",
            ));
        }
    }
    Ok(format!("data:audio/wav;base64,{data}"))
}

/// The model card's `{"audio_url": {"url": "data:audio/wav;base64,..."}}` (or
/// the URL alone); remote URLs are refused.
fn audio_url(p: &Value) -> Result<String, Refused> {
    let Some(au) = field(p, "audio_url") else {
        return Err(Refused::request(
            "an audio_url content part must contain audio_url",
        ));
    };
    let u = if au.is_object() {
        let Some(u) = field(au, "url") else {
            return Err(Refused::request("audio_url must contain a url string"));
        };
        u
    } else {
        au
    };
    let Some(s) = u.as_str().filter(|s| !s.is_empty()) else {
        return Err(Refused::request("audio_url must contain a url string"));
    };
    if !s.get(..5).is_some_and(|p| p.eq_ignore_ascii_case("data:")) {
        return Err(Refused::request(
            "audio_url must be a data URL holding a WAV file; remote audio URLs are unsupported",
        ));
    }
    Ok(s.to_string())
}

/// A content part this module wrote: an audio clip's data URL, else None.
fn clip_url(p: &Value) -> Option<&str> {
    if !json::type_is(p, PART_TYPE) {
        return None;
    }
    field(p, PART_TYPE)?.as_object()?.get("url")?.as_str()
}

/// The messages as the template reads them: a user turn's clips become
/// `locator`-newline prefixes before its text.
pub fn for_template(messages: &Value, locator: &str) -> Value {
    let Some(items) = messages.as_array() else {
        return messages.clone();
    };
    let mut out: Option<Vec<Value>> = None;
    for (i, m) in items.iter().enumerate() {
        let Some(content) = field(m, "content").and_then(Value::as_array) else {
            continue;
        };
        let clips = content.iter().filter(|p| clip_url(p).is_some()).count();
        if clips == 0 {
            continue;
        }
        // the template moves leading "<locator>\n" prefixes behind the text:
        // "<text> <locator> <locator>"
        let mut text = String::new();
        for _ in 0..clips {
            text.push_str(locator);
            text.push('\n');
        }
        for p in content {
            if json::type_is(p, "text") {
                text.push_str(field(p, "text").and_then(Value::as_str).unwrap_or(""));
            }
        }
        let mut item = m.as_object().cloned().unwrap_or_default();
        item.insert("content".into(), Value::String(text));
        let list = out.get_or_insert_with(|| items.clone());
        list[i] = Value::Object(item);
    }
    match out {
        Some(list) => Value::Array(list),
        None => messages.clone(),
    }
}

/// The clips' data URLs in the order the template renders them.
fn clip_urls(messages: &Value) -> Vec<&str> {
    let mut out = Vec::new();
    let Some(items) = messages.as_array() else {
        return out;
    };
    for m in items {
        let Some(content) = field(m, "content").and_then(Value::as_array) else {
            continue;
        };
        for p in content {
            if let Some(u) = clip_url(p) {
                out.push(u);
            }
        }
    }
    out
}

/// The prompt with each locator token expanded to its clip's rows, the clips
/// at their positions, and the cache key.
pub fn expand(
    offer: Option<&AudioOffer<'_>>,
    messages: &Value,
    ids: &[u32],
    history_len: usize,
) -> Result<Option<Expanded>, Refused> {
    let Some(o) = offer else {
        return Ok(None);
    };
    let urls = clip_urls(messages);
    let marks = ids.iter().filter(|&&t| t == o.audio_token).count();
    if urls.is_empty() && marks == 0 {
        return Ok(None);
    }
    if marks != urls.len() {
        return Err(Refused::request(format!(
            "the prompt holds {marks} audio locators for {} audio parts; message text must not begin with {} and a newline",
            urls.len(),
            o.locator
        )));
    }
    if urls.len() > o.max_audios as usize {
        return Err(Refused::request(format!(
            "a request may hold at most {} audio clips; it has {}",
            o.max_audios,
            urls.len()
        )));
    }
    let mut prepared: Vec<PreparedAudio> = Vec::with_capacity(urls.len());
    let mut left = o.audio_tokens;
    for (i, u) in urls.iter().enumerate() {
        let bytes = images::data_bytes_of(u, MAX_AUDIO_BYTES, "audio")?;
        let clip = (o.prepare)(&bytes, left).map_err(|e| refusal(i, &e.to_string(), left))?;
        if clip.tokens == 0 || clip.tokens > left {
            return Err(refusal(i, "AudioTooLong", left));
        }
        left -= clip.tokens;
        prepared.push(clip);
    }
    let mut out_ids: Vec<u32> = Vec::new();
    let mut key: Vec<u32> = Vec::new();
    let mut clips: Vec<OwnedAudio> = Vec::new();
    let mut hist = history_len;
    let mut k = 0usize;
    let mut close: Option<u32> = None; // a one-row clip's identity half that the word after it carries
    for (src, &t) in ids.iter().enumerate() {
        if t != o.audio_token {
            out_ids.push(t);
            key.push(close.take().unwrap_or(t));
            continue;
        }
        let clip = &prepared[k];
        k += 1;
        clips.push(OwnedAudio {
            samples: clip.samples.clone(),
            at: out_ids.len() as u32,
            tokens: clip.tokens,
            hash: clip.hash,
        });
        for _ in 0..clip.tokens {
            out_ids.push(t);
        }
        key.push(image_key::open(clip.hash));
        for j in 1..clip.tokens as usize {
            key.push(if j == 1 {
                image_key::close(clip.hash)
            } else {
                image_key::row(clip.hash, j)
            });
        }
        close = if clip.tokens == 1 {
            Some(image_key::close(clip.hash))
        } else {
            None
        };
        if src < history_len {
            hist += clip.tokens as usize - 1;
        }
    }
    Ok(Some(Expanded {
        ids: out_ids,
        history_len: hist,
        audios: clips,
        cache_key: key,
    }))
}

fn refusal(i: usize, err: &str, budget: u32) -> Refused {
    let n = i + 1;
    let message = match err {
        "AudioTooLong" => format!(
            "audio {n} is longer than this request's audio budget of {budget} rows ({:.1} seconds)",
            f64::from(budget) * 0.08
        ),
        "WavNot16k" => format!("audio {n} must be sampled at 16 kHz"),
        "WavNotFinite" => format!("audio {n} has a sample that is NaN or infinite"),
        "WavNotMono" => format!("audio {n} must be mono"),
        "AudioTooShort" => format!("audio {n} is shorter than 20 ms"),
        _ => format!(
            "audio {n} could not be decoded; send a WAV file (16, 24 or 32-bit PCM or 32-bit float, 16 kHz, mono)"
        ),
    };
    Refused::request(message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fmt;
    use tensorfold_engine::vision::PrepareError;

    const CARD_PROMPT: &str = "Audio transcription. Language: as spoken. Wording: verbatim, including fillers and repetitions. Formatting: punctuation and capitalization. Output: transcript only.";
    const DUMP_IDS: [u32; 52] = [
        10, 25708, 1010, 11, 1010, 10, 3263, 1010, 32535, 15661, 1046, 26242, 1058, 1435,
        29930, 1046, 1488, 3592, 1058, 10564, 94503, 1044, 3907, 12369, 1428, 1321, 124440,
        1046, 6392, 33361, 1058, 34315, 65656, 1321, 8961, 3229, 1046, 27039, 1058, 21482,
        2342, 1046, 1032, 131072, 11, 1010, 10, 1503, 19464, 1010, 12, 13,
    ];

    #[derive(Debug)]
    struct Named(&'static str);
    impl fmt::Display for Named {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.0)
        }
    }
    impl std::error::Error for Named {}

    fn fake_prepare(bytes: &[u8], max_tokens: u32) -> Result<PreparedAudio, PrepareError> {
        if bytes.len() as u32 > max_tokens {
            return Err(Box::new(Named("AudioTooLong")));
        }
        Ok(PreparedAudio {
            samples: vec![0.0; bytes.len()],
            tokens: bytes.len() as u32,
            hash: tensorfold_core::wyhash::Wyhash::hash(0, bytes),
        })
    }

    type AudioPrepare<'a> =
        &'a (dyn Fn(&[u8], u32) -> Result<PreparedAudio, PrepareError> + Send + Sync);

    fn offer<'a>(
        prepare: AudioPrepare<'a>,
        audio_tokens: u32,
        max_audios: u32,
    ) -> AudioOffer<'a> {
        AudioOffer {
            prepare,
            audio_token: 131072,
            locator: "<|audio|>",
            audio_tokens,
            max_audios,
        }
    }

    fn test_offer<'a>(prepare: AudioPrepare<'a>) -> AudioOffer<'a> {
        offer(prepare, 64, 4)
    }

    fn msgs(text: &str) -> Value {
        crate::json_parse::parse_text(text.as_bytes()).expect("messages")
    }

    /// Mirrors `audio.zig:189` (the card's request).
    #[test]
    fn the_cards_request_one_locator_after_the_text_expanded_to_the_clips_rows_as_the_dump_lays_them_out() {
        let prepare = fake_prepare as fn(&[u8], u32) -> Result<PreparedAudio, PrepareError>;
        let o = test_offer(&prepare);
        let messages = msgs(&format!(
            "[{{\"role\": \"system\", \"content\": \"\"}}, {{\"role\": \"user\", \"content\": [{{\"type\": \"text\", \"text\": \"{CARD_PROMPT}\"}}, {{\"type\": \"audio_url\", \"audio_url\": {{\"url\": \"data:audio/wav,abcdefghijklmnopqrstuvwx\"}}}}]}}]"
        ));
        let view = for_template(&messages, "<|audio|>");
        assert_eq!(view[1]["content"], format!("<|audio|>\n{CARD_PROMPT}"));
        assert_eq!(view[0]["content"], "");
        let x = expand(Some(&o), &messages, &DUMP_IDS, 47).unwrap().unwrap();
        assert_eq!(x.ids.len(), 75);
        assert_eq!(&x.ids[0..43], &DUMP_IDS[0..43]);
        assert!(x.ids[43..67].iter().all(|&t| t == 131072));
        assert_eq!(&x.ids[67..], &DUMP_IDS[44..]);
        assert_eq!(x.history_len, 70);
        assert_eq!(x.audios.len(), 1);
        assert_eq!(x.audios[0].at, 43);
        assert_eq!(x.audios[0].tokens, 24);
        assert_eq!(x.ids.len(), x.cache_key.len());
        assert_eq!(image_key::open(x.audios[0].hash), x.cache_key[43]);
        assert_eq!(image_key::close(x.audios[0].hash), x.cache_key[44]);
        assert_eq!(&x.ids[67..], &x.cache_key[67..]);
    }

    /// Mirrors `audio.zig:214`.
    #[test]
    fn several_clips_each_locator_takes_its_own_clips_rows_in_order_keyed_by_the_clips_content() {
        let prepare = fake_prepare as fn(&[u8], u32) -> Result<PreparedAudio, PrepareError>;
        let o = test_offer(&prepare);
        let messages = msgs("[{\"role\": \"user\", \"content\": [{\"type\": \"audio_url\", \"audio_url\": {\"url\": \"data:,abc\"}}, {\"type\": \"audio_url\", \"audio_url\": {\"url\": \"data:,d\"}}]}, {\"role\": \"assistant\", \"content\": \"y\"}, {\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"and\"}, {\"type\": \"audio_url\", \"audio_url\": {\"url\": \"data:,abc\"}}]}]");
        let view = for_template(&messages, "<|audio|>");
        assert_eq!(view[0]["content"], "<|audio|>\n<|audio|>\n");
        assert_eq!(view[1], messages[1]);
        assert_eq!(view[2]["content"], "<|audio|>\nand");
        const L: u32 = 131072;
        let x = expand(Some(&o), &messages, &[1, L, 2, L, 3, 4, 5, L, 6], 5)
            .unwrap()
            .unwrap();
        assert_eq!(x.ids, vec![1, L, L, L, 2, L, 3, 4, 5, L, L, L, 6]);
        assert_eq!(x.history_len, 7);
        assert_eq!(x.audios.len(), 3);
        for ((at, n), clip) in [1u32, 5, 9].into_iter().zip([3u32, 1, 3]).zip(&x.audios) {
            assert_eq!(at, clip.at);
            assert_eq!(n, clip.tokens);
        }
        assert_eq!(x.cache_key[1..4], x.cache_key[9..12]);
        assert_ne!(x.cache_key[1], x.cache_key[5]);
        assert_eq!(image_key::close(x.audios[1].hash), x.cache_key[6]);
        assert_eq!(x.cache_key[4], 2);
    }

    /// Mirrors `audio.zig:243`.
    #[test]
    fn a_clip_past_the_requests_remaining_rows_or_one_clip_too_many_is_refused() {
        let prepare = fake_prepare as fn(&[u8], u32) -> Result<PreparedAudio, PrepareError>;
        let messages = msgs("[{\"role\": \"user\", \"content\": [{\"type\": \"audio_url\", \"audio_url\": {\"url\": \"data:,abcdefgh\"}}, {\"type\": \"audio_url\", \"audio_url\": {\"url\": \"data:,abcdefghij\"}}]}]");
        const L: u32 = 131072;
        let small = offer(&prepare, 12, 4);
        let err = expand(Some(&small), &messages, &[1, L, 2, L], 0)
            .err()
            .unwrap();
        assert_eq!(err.message, "audio 2 is longer than this request's audio budget of 4 rows (0.3 seconds)");
        let one = offer(&prepare, 64, 1);
        let err = expand(Some(&one), &messages, &[1, L, 2, L], 0).err().unwrap();
        assert_eq!(err.message, "a request may hold at most 1 audio clips; it has 2");
        let full = test_offer(&prepare);
        let err = expand(Some(&full), &messages, &[1, L, 2], 0).err().unwrap();
        assert_eq!(err.message, "the prompt holds 1 audio locators for 2 audio parts; message text must not begin with <|audio|> and a newline");
    }

    /// Mirrors `audio.zig:264`.
    #[test]
    fn messages_without_audio_pass_through_a_locator_with_no_clip_is_refused() {
        let prepare = fake_prepare as fn(&[u8], u32) -> Result<PreparedAudio, PrepareError>;
        let o = test_offer(&prepare);
        let messages = msgs("[{\"role\": \"user\", \"content\": \"hi\"}, {\"role\": \"assistant\", \"content\": \"hello\"}]");
        assert_eq!(for_template(&messages, "<|audio|>"), messages);
        assert!(expand(Some(&o), &messages, &[1, 2, 3], 2).unwrap().is_none());
        assert!(expand(None, &messages, &[1, 131072], 0).unwrap().is_none());
        assert!(expand(Some(&o), &messages, &[1, 131072, 3], 0).is_err());
    }

    /// Mirrors `audio.zig:279`.
    #[test]
    fn input_audio_and_audio_url_parts_normalize_to_one_data_url_part_twice_alike_other_sources_are_refused() {
        let parts = msgs("[{\"type\": \"input_audio\", \"input_audio\": {\"data\": \"UklGRg==\", \"format\": \"wav\"}}, {\"type\": \"audio_url\", \"audio_url\": {\"url\": \"data:audio/wav;base64,UklGRg==\"}}, {\"type\": \"input_audio\", \"input_audio\": {\"data\": \"UklGRg==\", \"format\": \"mp3\"}}, {\"type\": \"audio_url\", \"audio_url\": {\"url\": \"https://example.com/a.wav\"}}, {\"type\": \"audio_url\", \"audio_url\": {}}, {\"type\": \"input_audio\", \"input_audio\": {\"data\": \"\"}}]");
        for (p, kind) in parts.as_array().unwrap()[0..2]
            .iter()
            .zip(["input_audio", "audio_url"])
        {
            let once = part(p, kind).unwrap();
            let twice = part(&once, PART_TYPE).unwrap();
            assert_eq!(clip_url(&twice), Some("data:audio/wav;base64,UklGRg=="));
            assert_eq!(twice["type"], PART_TYPE);
        }
        let mut last = None;
        for (p, kind) in parts.as_array().unwrap()[2..]
            .iter()
            .zip(["input_audio", "audio_url", "audio_url", "input_audio"])
        {
            last = Some(part(p, kind).unwrap_err().message);
        }
        assert_eq!(last.as_deref(), Some("input_audio must contain a base64 data string"));
        assert_eq!(part(&json!({"input_audio": "x"}), "input_audio").unwrap_err().message, "input_audio must be an object with data and format");
        assert_eq!(part(&json!({"type": "audio_url", "image": 1}), "audio_url").unwrap_err().message, "audio parts cannot contain other media");
    }
}
