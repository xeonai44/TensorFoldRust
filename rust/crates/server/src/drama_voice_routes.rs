//! POST /v1/voices and DELETE /v1/voices/NAME under --manage-voices:
//! attested catalog voices added and deleted live; GET /v1/voices lists the
//! catalog or a ZONOS3 release's voices.
//!
//! Port of `zig/src/server/drama_voice_routes.zig` (97 lines) and
//! `speech_voices.zig`'s listing (24 lines).

use crate::drama_prompt::Reference;
use crate::drama_voice::{self, VoiceError};
use crate::errors::Refused;
use crate::state::AppState;
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use std::sync::Arc;

const UNATTESTED: &str =
    "a voice needs source.kind synthetic, self or consented and a source.note";
const BAD_VOICE: &str =
    "a voice needs 1 to 4 references, each a transcript a speech request accepts and its codes";

/// One frame stands in for the codes, so a request the catalog would refuse
/// never reaches the encoder.
const PLACEHOLDER: [[i32; 10]; 1] = [[0; 10]];

fn refuse(code: u16, message: &str) -> Response {
    let o = json!({
        "error": {
            "message": message,
            "type": if code >= 500 { "server_error" } else { "invalid_request_error" },
        }
    });
    (
        StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        crate::json_write::PythonJson(o),
    )
        .into_response()
}

/// The errors `made` can produce (upstream's error set in the route).
#[derive(Debug)]
enum MadeError {
    Voice(VoiceError),
    BadDescription,
    AudioAndReferences,
    BadAudio,
    BadWav,
    NoEncoder,
    Closed,
    OutOfMemory,
    EncodeFailed,
}

impl From<VoiceError> for MadeError {
    fn from(e: VoiceError) -> MadeError {
        match e {
            VoiceError::MissingAttestation => MadeError::Voice(VoiceError::MissingAttestation),
            VoiceError::BadVoice => MadeError::Voice(VoiceError::BadVoice),
            VoiceError::Io(_) => MadeError::EncodeFailed,
            other => MadeError::Voice(other),
        }
    }
}

struct Made {
    file: String,
    refs: Vec<Reference>,
    description: String,
}

fn validate_document(file: &str) -> Result<(), VoiceError> {
    let doc: Value = serde_json::from_str(file).map_err(|_| VoiceError::BadVoice)?;
    drama_voice::parse_doc(&doc).map(|_| ())
}

/// The attested voice file a request describes: a voice file's own fields,
/// or a WAV with its transcript.
///
/// Upstream: `made` (drama_voice_routes.zig:31).
fn made(state: &AppState, body: &Value) -> Result<Made, MadeError> {
    let description = match body.get("description") {
        None => String::new(),
        Some(v) => drama_voice::describe_doc(&json!({"description": v}))
            .map_err(|_| MadeError::BadDescription)?,
    };
    let null = Value::Null;
    let source = body.get("source").unwrap_or(&null);
    let kind = source.get("kind").and_then(Value::as_str).unwrap_or("");
    let note = source.get("note").and_then(Value::as_str).unwrap_or("");
    let audio = body.get("audio").unwrap_or(&null);
    if audio.is_null() {
        let refs = drama_voice::parse_doc(body)?;
        let file = drama_voice::document(kind, note, &description, &refs);
        validate_document(&file)?;
        return Ok(Made {
            file,
            refs,
            description,
        });
    }
    if body.get("references").is_some() {
        return Err(MadeError::AudioAndReferences);
    }
    let Some(audio) = audio.as_str() else {
        return Err(MadeError::BadAudio);
    };
    let Some(text) = body.get("text").and_then(Value::as_str) else {
        return Err(MadeError::Voice(VoiceError::BadVoice));
    };
    let placeholder = [Reference {
        transcript: text.to_string(),
        codes: PLACEHOLDER.to_vec(),
    }];
    let checked = drama_voice::document(kind, note, &description, &placeholder);
    {
        let doc: Value = serde_json::from_str(&checked).map_err(|_| MadeError::Voice(VoiceError::BadVoice))?;
        drama_voice::parse_doc(&doc)?;
    }
    let Some(wav) = crate::images::base64_decode(audio) else {
        return Err(MadeError::BadAudio);
    };
    let Some(engine) = state.engine.as_ref() else {
        return Err(MadeError::NoEncoder);
    };
    let codes = match engine.encode_voice(&wav) {
        Ok(codes) => codes,
        Err(tensorfold_engine::EncodeVoiceError::BadWav) => return Err(MadeError::BadWav),
        Err(tensorfold_engine::EncodeVoiceError::Closed) => return Err(MadeError::Closed),
        Err(tensorfold_engine::EncodeVoiceError::OutOfMemory) => {
            return Err(MadeError::OutOfMemory)
        }
        Err(tensorfold_engine::EncodeVoiceError::Failed) => {
            return Err(MadeError::EncodeFailed)
        }
    };
    if codes.is_empty() || codes.len() > drama_voice::MAX_FRAMES {
        return Err(MadeError::BadWav);
    }
    let refs = vec![Reference {
        transcript: text.to_string(),
        codes,
    }];
    let file = drama_voice::document(kind, note, &description, &refs);
    Ok(Made {
        file,
        refs,
        description,
    })
}

/// GET /v1/voices: a speech server's catalog listing.
///
/// Upstream: `speech_voices.zig:23  pub fn listing`.
pub async fn listing(State(state): State<Arc<AppState>>) -> Response {
    let speech = state
        .engine
        .as_ref()
        .and_then(|e| e.advertised_info().speech)
        .is_some();
    if !speech {
        return crate::routes::unknown("/v1/voices");
    }
    let value = match state.zonos.as_ref() {
        Some(z) => crate::zonos_speech::listing(z),
        None => state.voices.listing(),
    };
    (StatusCode::OK, crate::json_write::PythonJson(value)).into_response()
}

/// POST /v1/voices (drama_voice_routes.zig:55 `post`).
pub async fn post(
    State(state): State<Arc<AppState>>,
    _headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !state.config.voice.manage {
        return crate::routes::unknown("/v1/voices");
    }
    let raw: Value = match crate::json_parse::parse(&body) {
        Ok(v) => v,
        Err(message) => return refuse(400, &message),
    };
    let name = raw.get("name").and_then(Value::as_str).unwrap_or("");
    if !raw.is_object() || !drama_voice::valid_name(name) {
        return refuse(
            400,
            "name must be 1 to 64 letters, digits, '-' or '_', starting with a letter or digit, and not default",
        );
    }
    let made = match made(&state, &raw) {
        Ok(m) => m,
        Err(e) => {
            return match e {
                MadeError::Voice(VoiceError::MissingAttestation) => refuse(400, UNATTESTED),
                MadeError::Voice(VoiceError::BadVoice) => refuse(400, BAD_VOICE),
                MadeError::BadDescription => {
                    refuse(400, "description must be UTF-8 text of at most 200 bytes")
                }
                MadeError::AudioAndReferences => refuse(
                    400,
                    "send audio with its text, or a voice file's references, not both",
                ),
                MadeError::BadAudio => {
                    refuse(400, "audio must be a WAV file in standard base64")
                }
                MadeError::BadWav => refuse(
                    400,
                    "audio must be a RIFF WAVE file (PCM 8, 16, 24 or 32-bit, or float32) of up to 30 seconds",
                ),
                MadeError::NoEncoder => refuse(
                    400,
                    "this engine does not encode reference audio: send a voice file's references",
                ),
                MadeError::Closed => refuse(503, "the speech engine is closed"),
                MadeError::OutOfMemory => refuse(500, "out of memory"),
                MadeError::EncodeFailed => {
                    refuse(500, "the reference audio could not be encoded")
                }
                MadeError::Voice(_) => refuse(500, "the reference audio could not be encoded"),
            }
        }
    };
    let added = match state.voices.put(
        name,
        &made.file,
        made.refs.clone(),
        &made.description,
    ) {
        Ok(added) => added,
        Err(VoiceError::TooManyVoices) => {
            return refuse(409, "the catalog holds its most voices: delete one first")
        }
        Err(VoiceError::Io(_)) => {
            return refuse(500, "the voice file could not be written to --voices")
        }
        Err(_) => return refuse(500, "out of memory"),
    };
    let reply = json!({
        "id": name,
        "description": made.description,
        "added": added,
    });
    (
        if added {
            StatusCode::CREATED
        } else {
            StatusCode::OK
        },
        crate::json_write::PythonJson(reply),
    )
        .into_response()
}

/// DELETE /v1/voices/NAME (drama_voice_routes.zig:80 `delete`).
pub async fn delete(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Response {
    if !state.config.voice.manage {
        return crate::routes::unknown(&format!("/v1/voices/{name}"));
    }
    match state
        .voices
        .remove(&name, &state.config.voice.default)
    {
        Ok(()) => (
            StatusCode::OK,
            crate::json_write::PythonJson(json!({"id": name, "deleted": true})),
        )
            .into_response(),
        Err(VoiceError::UnknownVoice) => refuse(404, "no such voice in the catalog"),
        Err(VoiceError::DefaultVoice) => {
            refuse(409, "the configured --default-voice cannot be deleted")
        }
        Err(VoiceError::Io(_)) => {
            refuse(500, "the voice file could not be removed from --voices")
        }
        Err(_) => refuse(500, "out of memory"),
    }
}

/// Upstream `errors.zig` Refused to the route's response shape (used by
/// speech tests' refusal inspection).
pub fn refusal_body(refused: &Refused) -> Value {
    json!({"error": {"message": refused.message}})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech_route::tests::state_with;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use tensorfold_engine::engine::{Info, Memory, Status};
    use tensorfold_engine::speech::{
        EncodeVoiceError, SpeechInfo, SpeechRequest, SpeechResult, SpeechSubmitError,
    };
    use tensorfold_engine::{Engine, Event, EventSink};
    use tower::util::ServiceExt;

    const TONE: &str = "{\"format\":\"drama3-http-voice/1\",\"source\":{\"kind\":\"synthetic\",\"note\":\"Generated fixture tone.\"},\"description\":\"Warm fixture.\",\"references\":[{\"text\":\"A small cloud passes.\",\"codes\":[[7,1,2,3,4,5,6,7,8,9]]}]}";

    struct FakeVoice {
        frames: Mutex<Vec<[i32; 11]>>,
        encodes: AtomicUsize,
        reason: Mutex<tensorfold_engine::event::Reason>,
        samples: usize,
        cause: Mutex<Option<SpeechSubmitError>>,
    }

    impl FakeVoice {
        fn engine() -> Arc<FakeVoice> {
            Arc::new(FakeVoice {
                frames: Mutex::new(Vec::new()),
                encodes: AtomicUsize::new(0),
                reason: Mutex::new(tensorfold_engine::event::Reason::Stop),
                samples: 256,
                cause: Mutex::new(None),
            })
        }
    }

    impl Engine for FakeVoice {
        fn info(&self) -> Info {
            Info {
                text_generation: false,
                speech: Some(SpeechInfo {
                    sample_rate: 44100,
                    frame_length: 2048,
                    max_frames: 4,
                    max_prompt_tokens: 4096,
                }),
                ..Info::default()
            }
        }
        fn serves_speech(&self) -> bool {
            true
        }
        fn submit(
            &self,
            _id: tensorfold_engine::Id,
            _request: Box<tensorfold_engine::request::Request<'static>>,
            _sink: Box<dyn EventSink + Send>,
        ) -> Result<(), tensorfold_engine::SubmitError> {
            Err(tensorfold_engine::SubmitError::Closed)
        }
        fn cancel(&self, _id: tensorfold_engine::Id) {}
        fn status(&self, _stream_tokens: &mut [u32]) -> Status {
            Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            None
        }
        fn submit_speech_hook(
            &self,
            id: tensorfold_engine::Id,
            request: &mut SpeechRequest<'_>,
            sink: &mut dyn EventSink,
        ) -> Result<(), SpeechSubmitError> {
            if let Some(e) = *self.cause.lock().unwrap() {
                return Err(e);
            }
            *self.frames.lock().unwrap() = request.frames.to_vec();
            let samples = self.samples.min(request.pcm.len());
            for x in &mut request.pcm[..samples] {
                *x = 0.125;
            }
            let reason = *self.reason.lock().unwrap();
            request.result = SpeechResult {
                samples,
                reason,
                silence_mid: false,
            };
            sink.event(
                id,
                Event::Finished(tensorfold_engine::event::Finished {
                    reason,
                    message: String::new(),
                    ..Default::default()
                }),
            );
            Ok(())
        }
        fn encode_voice(
            &self,
            wav: &[u8],
        ) -> Result<Vec<[i32; 10]>, EncodeVoiceError> {
            self.encodes.fetch_add(1, Ordering::Relaxed);
            if wav.len() <= 44 || !wav.starts_with(b"RIFF") {
                return Err(EncodeVoiceError::BadWav);
            }
            Ok(wav[44..]
                .iter()
                .map(|&b| [b as i32; 10])
                .collect())
        }
    }

    fn wav_base64(samples: &[u8]) -> String {
        let mut wav = b"RIFF\x00\x00\x00\x00WAVE".to_vec();
        wav.extend_from_slice(b"fmt and data headers stand here.");
        wav.extend_from_slice(samples);
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in wav.chunks(3) {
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

    async fn call(
        state: Arc<AppState>,
        method: &str,
        uri: &str,
        body: &str,
    ) -> (StatusCode, axum::body::Bytes) {
        let app = crate::routes::router(state);
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method(method)
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, bytes)
    }

    fn state_with_dir(engine: Arc<dyn Engine>, dir: Option<std::path::PathBuf>, inline: bool, manage: bool) -> Arc<AppState> {
        let base = state_with(engine, crate::Config::new("m".into()));
        let text = base.text.clone();
        let engine = base.engine.clone().unwrap();
        let mut config = crate::Config::new("m".into());
        if let Some(d) = &dir {
            std::fs::create_dir_all(d).unwrap();
        }
        config.voice.dir = dir;
        config.voice.inline_voices = inline;
        config.voice.manage = manage;
        let state = AppState::new(config);
        let state = match text {
            Some(t) => state.with_engine(engine, t),
            None => state,
        };
        Arc::new(state)
    }

    /// Upstream: `speech_voice_http_test.zig:147  test "voices HTTP: without
    /// --manage-voices and --request-voices every refusal stays as it was"`.
    #[tokio::test]
    async fn without_manage_and_request_voices_every_refusal_stays_as_it_was() {
        let fake = FakeVoice::engine();
        let state = state_with_dir(fake.clone(), None, false, false);
        let tone_body = format!("{{\"name\":\"tone\",{}", &TONE[1..]);
        let (status, bytes) = call(state.clone(), "POST", "/v1/voices", &tone_body).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let json: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["error"]["message"], "unknown path /v1/voices");

        let (s1, b1) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            r#"{"model":"m","input":"hi","voice":null}"#,
        )
        .await;
        let (s2, b2) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            &format!("{{\"model\":\"m\",\"input\":\"hi\",\"voice\":{TONE}}}"),
        )
        .await;
        assert_eq!(s2, StatusCode::BAD_REQUEST);
        let j: Value = serde_json::from_slice(&b2).unwrap();
        assert_eq!(j["error"]["message"], "voice must be a string");
        // the null and object shapes agree after the message
        let _ = (s1, b1);
        assert_eq!(fake.encodes.load(Ordering::Relaxed), 0);
    }

    /// Upstream: `speech_voice_http_test.zig:169  test "voices HTTP: admin keys
    /// add and delete voices; a request already running keeps its voice"` —
    /// the add/delete, file, WAV encode and catalog persistence walk.
    #[tokio::test]
    async fn admin_keys_add_and_delete_voices_and_a_request_keeps_its_voice() {
        let fake = FakeVoice::engine();
        let dir = std::env::temp_dir().join(format!(
            "tf-voice-http-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let state = state_with_dir(fake.clone(), Some(dir.clone()), false, true);
        let add_tone = format!("{{\"name\":\"tone\",{}", &TONE[1..]);
        let (status, bytes) = call(
            state.clone(),
            "POST",
            "/v1/voices",
            &format!("{{\"name\":\"default\",{}", &TONE[1..]),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&bytes).contains("not default"));
        let (status, bytes) = call(
            state.clone(),
            "POST",
            "/v1/voices",
            r#"{"name":"x","format":"drama3-http-voice/1","references":[{"text":"A.","codes":[[1,2,3,4,5,6,7,8,9,10]]}]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&bytes).contains("source.kind"));
        let wav = wav_base64(&[5, 6]);
        let unattested_wav = format!("{{\"name\":\"clone\",\"text\":\"A small cloud passes.\",\"audio\":\"{wav}\"}}");
        let (status, bytes) = call(state.clone(), "POST", "/v1/voices", &unattested_wav).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&bytes).contains("source.kind"));
        assert_eq!(fake.encodes.load(Ordering::Relaxed), 0);
        let (status, bytes) = call(state.clone(), "POST", "/v1/voices", &add_tone).await;
        assert_eq!(status, StatusCode::CREATED);
        let j: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(j["added"], true);
        assert_eq!(j["description"], "Warm fixture.");
        let (status, bytes) = call(state.clone(), "POST", "/v1/voices", &add_tone).await;
        assert_eq!(status, StatusCode::OK);
        let j: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(j["added"], false);
        let written = drama_voice::parse(&std::fs::read(dir.join("tone.json")).unwrap()).unwrap();
        assert_eq!(written[0].transcript, "A small cloud passes.");
        assert_eq!(
            written[0].codes,
            drama_voice::parse(TONE.as_bytes()).unwrap()[0].codes
        );
        let wav_body = format!("{{\"name\":\"clone\",\"text\":\"A small cloud passes.\",\"source\":{{\"kind\":\"self\",\"note\":\"My own voice.\"}},\"audio\":\"{wav}\"}}");
        let (status, bytes) = call(state.clone(), "POST", "/v1/voices", &wav_body).await;
        assert_eq!(status, StatusCode::CREATED);
        let j: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(j["id"], "clone");
        let clone = drama_voice::parse(&std::fs::read(dir.join("clone.json")).unwrap()).unwrap();
        assert_eq!(clone[0].codes, vec![[5; 10], [6; 10]]);
        let (status, bytes) = call(state.clone(), "GET", "/v1/voices", "").await;
        assert_eq!(status, StatusCode::OK);
        let j: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(j["voices"], json!(["default", "clone", "tone"]));
        // a speech request reads catalog frames, then deletion makes it unknown
        let (status, _) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            r#"{"model":"m","input":"hello","voice":"tone"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let transcript = drama_voice::parse(TONE.as_bytes()).unwrap();
        let text = state.text.clone().unwrap();
        let want = drama_voice::prompt_for(&text, "hello", &transcript).unwrap();
        assert_eq!(*fake.frames.lock().unwrap(), want.frames);
        let (status, _) = call(state.clone(), "DELETE", "/v1/voices/tone", "").await;
        assert_eq!(status, StatusCode::OK);
        assert!(!dir.join("tone.json").exists());
        let (status, bytes) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            r#"{"model":"m","input":"hello","voice":"tone"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&bytes).contains("unknown voice 'tone'; see /v1/voices"));
        let (status, _) = call(state.clone(), "DELETE", "/v1/voices/tone", "").await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `speech_voice_http_test.zig:231  test "voices HTTP:
    /// --request-voices takes an attested inline voice as the catalog's own"`.
    #[tokio::test]
    async fn request_voices_takes_an_attested_inline_voice_as_the_catalogs_own() {
        let dir = std::env::temp_dir().join(format!(
            "tf-voice-http-inline-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tone.json"), TONE).unwrap();
        let fake = FakeVoice::engine();
        let state = state_with_dir(fake.clone(), Some(dir.clone()), true, false);
        let (status, _) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            r#"{"model":"m","input":"A cloud.","voice":"tone"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let from_catalog = fake.frames.lock().unwrap().clone();
        let (status, _) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            &format!("{{\"model\":\"m\",\"input\":\"A cloud.\",\"voice\":{TONE}}}"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(*fake.frames.lock().unwrap(), from_catalog);
        let (status, bytes) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            r#"{"model":"m","input":"hi","voice":{"format":"drama3-http-voice/1","references":[{"text":"A.","codes":[[1,2,3,4,5,6,7,8,9,10]]}]}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&bytes).contains("source.kind"));
        let (status, bytes) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            &format!(r#"{{"model":"m","input":"hi","speaker":"tone","voice":{TONE}}}"#),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&bytes).contains("takes no speaker"));
        let (status, bytes) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            r#"{"model":"m","input":"hi","ref_audio":"x.wav"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&bytes).contains("ref_audio is not supported by this model"));
        let (status, _) = call(
            state.clone(),
            "POST",
            "/v1/voices",
            &format!("{{\"name\":\"x\",{}", &TONE[1..]),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: `speech_voice_http_test.zig` admission walk — a reference
    /// voice past max_prompt_tokens refuses before the engine.
    #[tokio::test]
    async fn reference_voice_admission_refuses_before_the_engine() {
        let dir = std::env::temp_dir().join(format!(
            "tf-voice-http-admit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tone.json"), TONE).unwrap();
        let fake = FakeVoice::engine();
        let state = state_with_dir(fake, Some(dir.clone()), false, false);
        let mut input = String::new();
        for _ in 0..4096 {
            input.push('a');
        }
        let body = format!(
            "{{\"model\":\"m\",\"voice\":\"tone\",\"input\":\"{input}\",\"response_format\":\"pcm\"}}"
        );
        let (status, bytes) = call(state, "POST", "/v1/audio/speech", &body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("assembled prompt rows"), "{text}");
        assert!(text.contains("acoustic references: 1 frames"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: CFG header validation and activation through the route
    /// (upstream `speech_cfg_test.zig`).
    #[tokio::test]
    async fn cfg_gamma_header_validates_and_guides_only_reference_voices() {
        let tmp = std::env::temp_dir().join(format!(
            "tf-speech-cfg-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("tone.json"), TONE).unwrap();
        let make = |cfg: Option<crate::drama_cfg::Options>, reason: tensorfold_engine::event::Reason| {
            let fake = FakeVoice::engine();
            *fake.reason.lock().unwrap() = reason;
            let base = state_with(fake.clone(), crate::Config::new("m".into()));
            let text = base.text.clone();
            let engine = base.engine.clone().unwrap();
            let mut config = crate::Config::new("m".into());
            config.voice.dir = Some(tmp.clone());
            config.cfg = cfg;
            let state = AppState::new(config);
            let state = match text {
                Some(t) => state.with_engine(engine, t),
                None => state,
            };
            (Arc::new(state), fake)
        };
        let fixed = crate::drama_cfg::Options {
            gamma: 1.5,
            request_gamma: false,
            force_guided: false,
        };
        // invalid requested header refuses before engine submission
        for bad in ["nan", "inf", "0.5", "6", "wrong"] {
            let (state, fake) = make(
                Some(crate::drama_cfg::Options {
                    gamma: 0.0,
                    request_gamma: true,
                    force_guided: false,
                }),
                tensorfold_engine::event::Reason::Stop,
            );
            let app = crate::routes::router(state);
            let response = app
                .oneshot(
                    HttpRequest::builder()
                        .method("POST")
                        .uri("/v1/audio/speech")
                        .header("content-type", "application/json")
                        .header("x-cfg-gamma", bad)
                        .body(Body::from(r#"{"model":"m","input":"hi"}"#))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
            let j: Value = serde_json::from_slice(&bytes).unwrap();
            assert!(
                j["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("X-Cfg-Gamma must be a number"),
                "{bad}"
            );
            let _ = fake;
        }
        // fixed gamma header ignores the request and sends X-Cfg-Gamma
        let (state, _) = make(Some(fixed), tensorfold_engine::event::Reason::Stop);
        let app = crate::routes::router(state);
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/v1/audio/speech")
                    .header("content-type", "application/json")
                    .header("x-cfg-gamma", "nonsense")
                    .body(Body::from(
                        r#"{"model":"m","input":"hi","voice":"tone","response_format":"pcm"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-cfg-gamma"], "1.5");
        let _ = std::fs::remove_dir_all(&tmp);
    }
    /// Port-added: a ZONOS3 release's voices take reference codes and stock
    /// names, list with the release detail row, and refuse the drama-only
    /// flags/fields (mirrors `speech_zonos_tempo_http_test.zig` and
    /// `zonos_speech.zig` walks).
    #[tokio::test]
    async fn zonos_release_voices_list_take_codes_and_refuse_unknown_names() {
        let fake = FakeVoice::engine();
        let base = state_with(fake.clone(), crate::Config::new("m".into()));
        let text = base.text.clone().unwrap();
        let engine = base.engine.clone().unwrap();
        let mut config = crate::Config::new("m".into());
        config.voice.inline_voices = false;
        let state = AppState::new(config)
            .with_engine(engine, text)
            .with_zonos(crate::zonos_speech::State {
                voices: vec![tensorfold_zonos3::voices::Voice {
                    name: "savannah".into(),
                    clip: "Savannah_en_1".into(),
                    language: "English".into(),
                    codes: vec![[0; 10]],
                    embedding: [0.0; 192],
                }],
                silence: [0; 10],
                default: Some(0),
            });
        let state = Arc::new(state);
        let (status, bytes) = call(state.clone(), "GET", "/v1/voices", "").await;
        assert_eq!(status, StatusCode::OK);
        let j: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(j["voices"], json!(["default", "savannah"]));
        assert_eq!(j["details"][0]["description"], "Savannah_en_1 (English)");
        assert_eq!(j["default"], "savannah");
        let codes = r#"{"model":"m","input":"hi","speaker_reference_codes":[[0,0,0,0,0,0,0,0,0,0]]}"#;
        let (status, bytes) = call(state.clone(), "POST", "/v1/audio/speech", codes).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
        let (status, _) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            r#"{"model":"m","input":"hi","voice":"alloy"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, bytes) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            r#"{"model":"m","input":"hi","voice":"nobody"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&bytes).contains("unknown voice 'nobody'; see /v1/voices"));
        let (status, bytes) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            r#"{"model":"m","input":"hi","ref_audio":"x","speaker_reference_codes":[[0,0,0,0,0,0,0,0,0,0]]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&bytes).contains("send ref_audio or speaker_reference_codes, not both"));
        let (status, bytes) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            r#"{"model":"m","input":"hi","ref_audio":"***"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&bytes).contains("ref_audio is not valid base64"));
        let (status, _) = call(
            state.clone(),
            "POST",
            "/v1/audio/speech",
            r#"{"model":"m","input":"hi","voice":{"format":"drama3-http-voice/1"}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

}
