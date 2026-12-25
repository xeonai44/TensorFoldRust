//! Startup-owned voice references; only catalog names, never request paths,
//! select files.
//!
//! Port of `zig/src/server/drama_voice.zig` (323 lines) and the voice file
//! serializer of `drama_voice_tool.zig`'s `document`. The Zig allocator
//! parameters become owned strings and Vecs.

use crate::drama_admission;
use crate::drama_prompt::{self, Built, Reference};
use crate::errors::Refused;
use crate::Text;
use serde_json::{json, Value};
use std::path::Path;

/// One catalog voice: its name, references and one-line description.
///
/// Upstream: `Voice` (drama_voice.zig:12).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Voice {
    pub name: String,
    pub references: Vec<Reference>,
    pub description: String,
}

/// Upstream: `max_frames` (drama_voice.zig:13) — 30 s of 44100 Hz frames.
pub const MAX_FRAMES: usize = (30 * 44100usize).div_ceil(2048);
/// Upstream: `max_file_bytes` (drama_voice.zig:14).
pub const MAX_FILE_BYTES: usize = 256 * 1024;

/// The voice module's refusals (upstream's error set plus file IO).
#[derive(Debug)]
pub enum VoiceError {
    BadVoice,
    MissingAttestation,
    BadVoiceName,
    TooManyVoices,
    UnknownVoice,
    DefaultVoice,
    StreamTooLong,
    Io(std::io::Error),
}

impl std::fmt::Display for VoiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VoiceError::BadVoice => "BadVoice",
            VoiceError::MissingAttestation => "MissingAttestation",
            VoiceError::BadVoiceName => "BadVoiceName",
            VoiceError::TooManyVoices => "TooManyVoices",
            VoiceError::UnknownVoice => "UnknownVoice",
            VoiceError::DefaultVoice => "DefaultVoice",
            VoiceError::StreamTooLong => "StreamTooLong",
            VoiceError::Io(e) => return e.fmt(f),
        })
    }
}

impl std::error::Error for VoiceError {}

impl From<std::io::Error> for VoiceError {
    fn from(e: std::io::Error) -> VoiceError {
        VoiceError::Io(e)
    }
}

/// Upstream: `validName` (drama_voice.zig:16).
pub fn valid_name(name: &str) -> bool {
    if name.is_empty()
        || name.len() > 64
        || !name.as_bytes()[0].is_ascii_alphanumeric()
        || name.eq_ignore_ascii_case("default")
    {
        return false;
    }
    name.bytes()
        .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

fn bounded_text(value: Option<&Value>, limit: usize) -> Result<String, VoiceError> {
    let Some(Value::String(s)) = value else {
        return Err(VoiceError::BadVoice);
    };
    if s.len() > limit
        || s.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n')).is_empty()
    {
        return Err(VoiceError::BadVoice);
    }
    Ok(s.clone())
}

fn str_field<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value.get(key).and_then(Value::as_str)
}

/// Upstream: `parse` (drama_voice.zig:24).
pub fn parse(bytes: &[u8]) -> Result<Vec<Reference>, VoiceError> {
    if bytes.len() > MAX_FILE_BYTES {
        return Err(VoiceError::BadVoice);
    }
    let doc: Value = serde_json::from_slice(bytes).map_err(|_| VoiceError::BadVoice)?;
    parse_doc(&doc)
}

/// A parsed voice file, or an inline voice object, checked as a catalog file
/// is.
///
/// Upstream: `parseDoc` (drama_voice.zig:34).
pub fn parse_doc(doc: &Value) -> Result<Vec<Reference>, VoiceError> {
    if !doc.is_object() || str_field(doc, "format").unwrap_or("") != "drama3-http-voice/1" {
        return Err(VoiceError::BadVoice);
    }
    let Some(source) = doc.get("source") else {
        return Err(VoiceError::MissingAttestation);
    };
    let Some(kind) = str_field(source, "kind") else {
        return Err(VoiceError::MissingAttestation);
    };
    if !matches!(kind, "synthetic" | "self" | "consented") {
        return Err(VoiceError::MissingAttestation);
    }
    if bounded_text(source.get("note"), 4096).is_err() {
        return Err(VoiceError::MissingAttestation);
    }
    let Some(values) = doc.get("references").and_then(Value::as_array) else {
        return Err(VoiceError::BadVoice);
    };
    if values.is_empty() || values.len() > 4 {
        return Err(VoiceError::BadVoice);
    }
    let mut refs = Vec::with_capacity(values.len());
    for value in values {
        let transcript = bounded_text(value.get("text"), 4096)?;
        if drama_prompt::problem(&transcript).is_some() {
            return Err(VoiceError::BadVoice);
        }
        let Some(rows) = value.get("codes").and_then(Value::as_array) else {
            return Err(VoiceError::BadVoice);
        };
        if rows.is_empty() || rows.len() > MAX_FRAMES {
            return Err(VoiceError::BadVoice);
        }
        let mut codes = Vec::with_capacity(rows.len());
        for row in rows {
            let Some(cells) = row.as_array() else {
                return Err(VoiceError::BadVoice);
            };
            if cells.len() != 10 {
                return Err(VoiceError::BadVoice);
            }
            let mut code = [0i32; 10];
            for (i, cell) in cells.iter().enumerate() {
                let Some(n) = cell.as_i64() else {
                    return Err(VoiceError::BadVoice);
                };
                let cap = if i == 0 { 4096 } else { 1024 };
                if n < 0 || n >= cap {
                    return Err(VoiceError::BadVoice);
                }
                code[i] = n as i32;
            }
            codes.push(code);
        }
        refs.push(Reference { transcript, codes });
    }
    Ok(refs)
}

fn describe(doc: &Value) -> Result<String, VoiceError> {
    let Some(v) = doc.get("description") else {
        return Ok(String::new());
    };
    let Some(s) = v.as_str() else {
        return Err(VoiceError::BadVoice);
    };
    if s.len() > 200 {
        return Err(VoiceError::BadVoice);
    }
    Ok(s.to_string())
}

/// A checked file's optional one-line `description`, shown in the listing.
///
/// Upstream: `describeDoc` (drama_voice.zig:76).
pub fn describe_doc(doc: &Value) -> Result<String, VoiceError> {
    describe(doc)
}

/// Every `.json` voice under `path`, sorted by name.
///
/// Upstream: `load` (drama_voice.zig:84).
pub fn load(path: &Path) -> Result<Vec<Voice>, VoiceError> {
    let mut voices: Vec<Voice> = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        let Some(stem) = name.strip_suffix(".json") else {
            continue;
        };
        if !entry.file_type()?.is_file() || !valid_name(stem) {
            return Err(VoiceError::BadVoiceName);
        }
        if voices.len() >= 256 {
            return Err(VoiceError::TooManyVoices);
        }
        let bytes = std::fs::read(entry.path())?;
        if bytes.len() > MAX_FILE_BYTES {
            return Err(VoiceError::StreamTooLong);
        }
        let references = parse(&bytes)?;
        let doc: Value = serde_json::from_slice(&bytes).map_err(|_| VoiceError::BadVoice)?;
        let description = describe_doc(&doc)?;
        voices.push(Voice {
            name: stem.to_string(),
            references,
            description,
        });
    }
    voices.sort_by(|l, r| l.name.as_bytes().cmp(r.name.as_bytes()));
    Ok(voices)
}

/// The references `requested` selects: default or empty names the configured
/// default, "default" alone means no references.
///
/// Upstream: `select` (drama_voice.zig:106).
pub fn select(
    voices: &[Voice],
    default: &str,
    requested: &str,
) -> Result<Vec<Reference>, VoiceError> {
    let name = if requested.is_empty() || requested.eq_ignore_ascii_case("default") {
        default
    } else {
        requested
    };
    if name == "default" {
        return Ok(Vec::new());
    }
    for voice in voices {
        if voice.name == name {
            return Ok(voice.references.clone());
        }
    }
    Err(VoiceError::UnknownVoice)
}

/// A voice's prompt: its ids and frame rows, `text_rows` of them the
/// request's own text.
///
/// Upstream: `Prompt` (drama_voice.zig:133).
#[derive(Clone, Debug, PartialEq)]
pub struct Prompt {
    pub prompt: Vec<u32>,
    pub frames: Vec<[i32; 11]>,
    pub reference_rows: u32,
    pub text_rows: u32,
}

/// Upstream: `pass-through` `build` (drama_voice.zig:120).
pub fn build(tokenizer: &Text, input: &str, refs: &[Reference]) -> Result<Built, VoiceError> {
    drama_prompt::build(tokenizer, input, refs).map_err(|_| VoiceError::BadVoice)
}

/// A voice's prompt ids and frame rows for an input.
///
/// Upstream: `promptFor` (drama_voice.zig:136).
pub fn prompt_for(
    tokenizer: &Text,
    input: &str,
    refs: &[Reference],
) -> Result<Prompt, VoiceError> {
    let built = build(tokenizer, input, refs)?;
    let prompt = built.frames.iter().map(|row| row[0] as u32).collect();
    Ok(Prompt {
        prompt,
        frames: built.frames,
        reference_rows: built.reference_rows,
        text_rows: built.text_rows,
    })
}

/// A voice's prompt for a speech request; None when the request named no
/// voice.
///
/// Upstream: `requestPrompt` (drama_voice.zig:148).
pub fn request_prompt(
    tokenizer: &Text,
    sp: tensorfold_engine::SpeechInfo,
    input: &str,
    refs: &[Reference],
) -> Result<Option<Prompt>, Refused> {
    if refs.is_empty() {
        return Ok(None);
    }
    if let Some(message) = drama_prompt::problem(input) {
        return Err(Refused::request(message));
    }
    let made = prompt_for(tokenizer, input, refs).map_err(|_| {
        Refused::other("the tokenizer cannot encode this voice prompt")
    })?;
    drama_admission::check(
        made.text_rows as usize,
        refs,
        made.frames.len(),
        sp.max_prompt_tokens as usize,
    )?;
    Ok(Some(made))
}

/// GET /v1/voices's listing: `{"voices": ["default", ...], "details": [...]}`.
///
/// Upstream: `listing` (drama_voice.zig:160).
pub fn listing(voices: &[Voice]) -> Value {
    let mut data: Vec<Value> = Vec::with_capacity(voices.len() + 1);
    data.push(json!("default"));
    for voice in voices {
        data.push(json!(voice.name));
    }
    let details: Vec<Value> = voices
        .iter()
        .map(|voice| json!({"id": voice.name, "description": voice.description}))
        .collect();
    json!({"voices": data, "details": details})
}

/// The voice file's JSON, accepted by the catalog's own parser.
///
/// Upstream: `document` (drama_voice_tool.zig:232).
pub fn document(kind: &str, note: &str, description: &str, refs: &[Reference]) -> String {
    use std::fmt::Write as _;
    let q = |s: &str| serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into());
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"format\": \"drama3-http-voice/1\", \"source\": {{\"kind\": {}, \"note\": {}",
        q(kind),
        q(note)
    );
    if !description.is_empty() {
        let _ = write!(out, "}}, \"description\": {}", q(description));
    } else {
        out.push('}');
    }
    out.push_str(",\n\"references\": [");
    for (r, reference) in refs.iter().enumerate() {
        out.push_str(if r == 0 { "\n{\"text\": " } else { ",\n{\"text\": " });
        out.push_str(&q(&reference.transcript));
        out.push_str(", \"codes\": [");
        for (f, frame) in reference.codes.iter().enumerate() {
            out.push_str(if f == 0 { "[" } else { ", [" });
            for (c, code) in frame.iter().enumerate() {
                if c > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "{code}");
            }
            out.push(']');
        }
        out.push_str("]}");
    }
    out.push_str("\n]}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = "{\"format\":\"drama3-http-voice/1\",\"source\":{\"kind\":\"synthetic\",\"note\":\"Generated integer codes.\"},\n\"references\":[{\"text\":\"A small cloud passes.\",\"codes\":[[4095,1,2,3,4,5,6,7,8,1023]]}]}";

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-drama-voice-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Upstream: `drama_voice.zig:178  test "voices: synthetic parsing,
    /// attestation, bounds and selection"` — the parsing, bounds, file load
    /// and selection half.
    #[test]
    fn voices_synthetic_parsing_attestation_bounds_and_selection() {
        let refs = parse(FIXTURE.as_bytes()).expect("valid voice");
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].transcript, "A small cloud passes.");
        assert_eq!(refs[0].codes[0][0], 4095);
        assert_eq!(refs[0].codes[0][9], 1023);

        let dir = temp_dir("parse");
        std::fs::write(dir.join("tone.json"), FIXTURE).unwrap();
        let loaded = load(&dir).expect("load");
        assert_eq!(loaded[0].name, "tone");
        assert_eq!(loaded[0].references[0].codes, refs[0].codes);

        // padded to the exact file limit parses; one byte over refuses
        let mut padded = FIXTURE.as_bytes().to_vec();
        padded.resize(MAX_FILE_BYTES, b' ');
        let at_limit = parse(&padded).expect("boundary");
        assert_eq!(at_limit[0].codes, refs[0].codes);
        padded.push(b' ');
        assert!(matches!(parse(&padded), Err(VoiceError::BadVoice)));
        std::fs::write(dir.join("tone.json"), &padded).unwrap();
        assert!(matches!(load(&dir), Err(VoiceError::StreamTooLong)));

        std::fs::write(dir.join("tone.json"), "{\"format\":\"drama3-http-voice/1\"}").unwrap();
        assert!(matches!(load(&dir), Err(VoiceError::MissingAttestation)));

        let voices = vec![Voice {
            name: "tone".into(),
            references: refs.clone(),
            description: String::new(),
        }];
        assert_eq!(select(&voices, "tone", "default").unwrap(), refs);
        assert_eq!(select(&voices, "default", "tone").unwrap(), refs);
        assert!(select(&[], "default", "").unwrap().is_empty());
        assert!(matches!(
            select(&voices, "default", "../tone"),
            Err(VoiceError::UnknownVoice)
        ));
        assert_eq!(
            serde_json::to_string(&listing(&voices)).unwrap(),
            "{\"voices\":[\"default\",\"tone\"],\"details\":[{\"id\":\"tone\",\"description\":\"\"}]}"
        );
        assert_eq!(describe_doc(&serde_json::from_str::<Value>(FIXTURE).unwrap()).unwrap(), "");
        let described = format!("{{\"description\":\"Calm.\",{}", &FIXTURE[1..]);
        assert_eq!(
            describe_doc(&serde_json::from_str::<Value>(&described).unwrap()).unwrap(),
            "Calm."
        );
        assert!(matches!(
            describe_doc(&serde_json::from_str::<Value>("{\"description\":7}").unwrap()),
            Err(VoiceError::BadVoice)
        ));

        let mut doc: Value = serde_json::from_str(FIXTURE).unwrap();
        doc.as_object_mut().unwrap().remove("source");
        assert!(matches!(parse_doc(&doc), Err(VoiceError::MissingAttestation)));
        for bad in ["", " ", "null", "{\"kind\":\"synthetic\"}", "{\"kind\":\"other\",\"note\":\"n\"}"] {
            let bytes = format!("{{\"format\":\"drama3-http-voice/1\",\"source\":{bad}}}");
            let got = serde_json::from_str::<Value>(&bytes)
                .map_err(|_| VoiceError::BadVoice)
                .and_then(|d| parse_doc(&d));
            let want = if bad.is_empty() || bad == " " {
                VoiceError::BadVoice
            } else {
                VoiceError::MissingAttestation
            };
            assert!(matches!(got, Err(ref e) if std::mem::discriminant(e) == std::mem::discriminant(&want)), "{bad}: {got:?}");
        }
        for codes in [
            "[]",
            "[[0]]",
            "[[-1,0,0,0,0,0,0,0,0,0]]",
            "[[4096,0,0,0,0,0,0,0,0,0]]",
            "[[0,1024,0,0,0,0,0,0,0,0]]",
            "[[0.0,0,0,0,0,0,0,0,0,0]]",
        ] {
            let bytes = format!("{{\"format\":\"drama3-http-voice/1\",\"source\":{{\"kind\":\"synthetic\",\"note\":\"Generated.\"}},\"references\":[{{\"text\":\"A cloud.\",\"codes\":{codes}}}]}}");
            assert!(parse(bytes.as_bytes()).is_err(), "{codes}");
        }
        for name in ["default", "DEFAULT", "../tone", "a/b", ""] {
            assert!(!valid_name(name), "{name}");
        }
        let mut bounded: Value = serde_json::from_str(FIXTURE).unwrap();
        let code = json!([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let many = vec![code; MAX_FRAMES + 1];
        bounded["references"][0]["codes"] = json!(many);
        assert!(parse_doc(&bounded).is_err());
        bounded["references"][0]["codes"] = json!(many[..MAX_FRAMES]);
        assert!(parse_doc(&bounded).is_ok());
        bounded["references"][0]["codes"] = json!(many[..1]);
        bounded["references"][0]["text"] = json!("a".repeat(4097));
        assert!(parse_doc(&bounded).is_err());
        bounded["references"][0]["text"] = json!("a".repeat(4096));
        assert!(parse_doc(&bounded).is_ok());
        bounded["references"][0]["text"] = json!("A cloud.");
        let repeated = vec![bounded["references"][0].clone(); 5];
        bounded["references"] = json!(repeated);
        assert!(parse_doc(&bounded).is_err());
        bounded["references"] = json!(repeated[..4]);
        assert_eq!(parse_doc(&bounded).unwrap().len(), 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: the file serializer round-trips through the parser.
    #[test]
    fn document_round_trips_and_carries_the_description() {
        let refs = parse(FIXTURE.as_bytes()).unwrap();
        let text = document("synthetic", "Generated.", "Calm.", &refs);
        let parsed = parse(text.as_bytes()).unwrap();
        assert_eq!(parsed, refs);
        let doc: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(describe_doc(&doc).unwrap(), "Calm.");
    }
}
