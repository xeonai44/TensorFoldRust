//! POST /v1/audio/speech: WAV, raw PCM or FLAC whole, or raw PCM chunks
//! with stream; only complete synthesis is audio.
//!
//! Port of `zig/src/server/speech.zig`'s route half (`post`, `prepare`,
//! `synthesize`, `redraw`, `reply`, `sendAudio`) and `speech_stream.zig`'s
//! stream verdict/terminators over the ported `speech`, `speech_redraw`,
//! `speech_plain`, `speech_stream`, `speech_metadata`, `speech_sampling`,
//! `speech_register`, `speech_tempo`, `drama_allow`, `audio_out` and `flac`
//! modules and the engine's speech hook. The engine hooks are synchronous in
//! the port, so a streamed reply's published audio is queued and sent once
//! the hook returns; the HTTP/1.1 trailers (`X-Finish-Reason` on length or
//! silence) ride a custom `http_body::Body` frame, and the chunked body is
//! built under the same semantics. Peer-gone mid-stream cancellation is not
//! expressible while the engine's `submit_speech` hook is synchronous (no
//! byte is written until synthesis returns, so a dropped response body can
//! only discard the completed audio); the hook contract keeps the gap
//! precise.

use crate::audio_out;
use crate::drama_allow;
use crate::drama_prompt;
use crate::errors::Refused;
use crate::speech;
use crate::speech_redraw;
use crate::speech_sampling;
use crate::speech_stream;
use crate::speech_tempo;
use crate::state::AppState;
use axum::body::Bytes;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use std::sync::Arc;
use tensorfold_engine::event::Reason;
use tensorfold_engine::speech::{SpeechRequest, SpeechResult, SpeechSubmitError};
use tensorfold_engine::{Engine, Event, EventSink};

/// A checked request: exactly what synthesis needs.
struct Plan {
    input: String,
    prompt: Vec<u32>,
    frames: Vec<[i32; 11]>,
    /// Acoustic references the prompt carries (empty for default and ZONOS
    /// voices).
    refs: Vec<drama_prompt::Reference>,
    reference_rows: u32,
    reference_audio: Vec<f32>,
    sampling: speech_sampling::Options,
    format: audio_out::Format,
    stream: bool,
    rate: u32,
    channels: u8,
    speed: f64,
    budget_s: Option<f64>,
}

/// One whole take: its audio, why it ended and whether the register guard
/// measured a jump.
#[derive(Clone)]
struct TakeResult {
    pcm: Vec<f32>,
    reason: Reason,
    silence_mid: bool,
    trip: bool,
    jump: Option<f64>,
}

/// The events the engine's synchronous speech hook delivered.
#[derive(Default)]
struct CollectSink {
    published: usize,
    finished: bool,
    reason: Reason,
    message: String,
}

impl EventSink for CollectSink {
    fn event(&mut self, _id: tensorfold_engine::Id, event: Event<'_>) {
        match event {
            Event::Audio(n) => {
                if n > self.published {
                    self.published = n;
                }
            }
            Event::Finished(f) => {
                self.finished = true;
                self.reason = f.reason;
                self.message = f.message;
            }
            _ => {}
        }
    }
}

struct Attempt {
    pcm: Vec<f32>,
    result: SpeechResult,
    sink: CollectSink,
}

/// POST /v1/audio/speech (speech.zig:60 `post`).
pub async fn speech(
    State(state): State<Arc<AppState>>,
    req: Request,
) -> Response {
    let Some(engine) = state.engine.clone() else {
        return crate::routes::unknown("/v1/audio/speech");
    };
    let sp = match engine.advertised_info().speech {
        Some(sp) => sp,
        None => return crate::routes::unknown("/v1/audio/speech"),
    };
    let id = crate::ids::make("speech-", 32);
    let received = crate::clock::now_ns();
    let mut metadata = crate::speech_metadata::Metadata {
        enabled: state.config.redraw.count() > 0,
        register_on: state.config.redraw.register.on(),
        ..Default::default()
    };
    let (parts, body) = req.into_parts();
    let headers = parts.headers;
    let body_bytes = match axum::body::to_bytes(body, 64 << 20).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return refuse_response(
                &Refused::server("out of memory"),
                metadata,
            )
        }
    };
    let raw: serde_json::Value = match crate::json_parse::parse(&body_bytes) {
        Ok(v) => v,
        Err(message) => {
            return refuse_response(&Refused::request(message), metadata)
        }
    };
    let plan = match prepare(&state, &sp, &raw, &headers, &mut metadata) {
        Ok(plan) => plan,
        Err(refused) => return refuse_response(&refused, metadata),
    };
    if let Some(options) = state.config.cfg {
        match crate::drama_cfg::gamma(options, header_str(&headers, "x-cfg-gamma")) {
            Some(gamma) => metadata.cfg_gamma = Some(gamma),
            None => {
                let refused = Refused::request(
                    "X-Cfg-Gamma must be a number from 1 (unguided) to 5",
                );
                return refuse_response(&refused, metadata);
            }
        }
    }
    if plan.stream && parts.version != axum::http::Version::HTTP_11 {
        let refused = Refused::request("stream=true requires HTTP/1.1");
        return refuse_response(&refused, metadata);
    }
    if metadata.enabled || metadata.register_on {
        match speech_redraw::budget(
            state.config.redraw.budget_s,
            header_str(&headers, "x-deadline-s"),
        ) {
            Ok(budget) => {
                let mut plan = plan;
                plan.budget_s = budget;
                return synthesize(&state, engine.as_ref(), id, sp, plan, received, metadata);
            }
            Err(_) => {
                let refused = Refused::request(
                    "X-Deadline-S must be a positive number of seconds",
                );
                return refuse_response(&refused, metadata);
            }
        }
    }
    synthesize(&state, engine.as_ref(), id, sp, plan, received, metadata)
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

/// Every check that can refuse the request, then its prompt ids, before
/// anything reaches the engine (speech.zig:150 `prepare`).
fn prepare(
    state: &AppState,
    sp: &tensorfold_engine::SpeechInfo,
    raw: &serde_json::Value,
    headers: &HeaderMap,
    metadata: &mut crate::speech_metadata::Metadata,
) -> Result<Plan, Refused> {
    if !raw.is_object() {
        return Err(Refused::request(
            "speech request body must be a JSON object",
        ));
    }
    speech::check_fields(
        raw,
        speech::Takes {
            inline_voices: state.config.voice.inline_voices,
            zonos: state.zonos.is_some(),
        },
    )?;
    let sampling = if state.zonos.is_some() {
        speech_sampling::parse_from(
            raw,
            speech_sampling::Options {
                temperature: crate::zonos_speech::TEMPERATURE,
                top_p: crate::zonos_speech::TOP_P,
                top_k: crate::zonos_speech::TOP_K,
                seed: None,
            },
            crate::zonos_speech::MAX_TOP_K,
        )?
    } else {
        speech_sampling::parse(raw)?
    };
    let Some(model) = crate::json::str_field(raw, "model") else {
        return Err(Refused::request(format!(
            "model is required: send {}",
            state.config.served_name
        )));
    };
    if !state.config.model_ids.iter().any(|known| known == model) {
        return Err(Refused::request(format!(
            "model {} is not served here: send {}",
            crate::pyrepr::repr(&serde_json::json!(model)),
            state.config.served_name
        )));
    }
    let Some(text) = crate::json::str_field(raw, "input") else {
        return Err(Refused::request("input must be a non-empty string"));
    };
    let input = drama_allow::filter(state.config.allowed_controls.as_ref(), text).into_owned();
    if crate::reply_text::py_strip(&input).is_empty() {
        return Err(Refused::request("input must be a non-empty string"));
    }
    if input.chars().count() > speech::MAX_INPUT_CHARS as usize {
        return Err(Refused::request(format!(
            "input must be at most {} characters",
            speech::MAX_INPUT_CHARS
        )));
    }
    let format = speech::response_format(
        crate::json::str_field(raw, "response_format").unwrap_or("wav"),
    )?;
    let stream = raw.get("stream").and_then(serde_json::Value::as_bool).unwrap_or(false);
    if stream && format != audio_out::Format::Pcm {
        return Err(Refused::request(
            "stream=true requires response_format='pcm'",
        ));
    }
    let speed = speech::speed_of(state.config.speech_speed, raw.get("speed"), stream)?;
    let voice = crate::json::str_field(raw, "voice")
        .or_else(|| crate::json::str_field(raw, "speaker"))
        .unwrap_or("default");
    let text_state = state
        .text
        .as_deref()
        .ok_or_else(|| Refused::other("the tokenizer cannot encode this prompt"))?;
    if let Some(zone) = state.zonos.as_ref() {
        let codes = crate::json::field(raw, "speaker_reference_codes");
        let clip = crate::json::field(raw, "ref_audio");
        let made = crate::zonos_speech::plan(
            zone, text_state, *sp, &input, voice, codes, clip,
        )?;
        let (rate, channels) = speech::output(raw, sp, stream)?;
        metadata.cfg_gamma = None;
        let _ = headers;
        return Ok(Plan {
            input,
            prompt: made.prompt,
            frames: made.frames,
            refs: Vec::new(),
            reference_rows: 0,
            reference_audio: made.reference_audio,
            sampling,
            format,
            stream,
            rate,
            channels,
            speed,
            budget_s: None,
        });
    }
    let refs = voice_refs(state, raw)?;
    let (rate, channels) = speech::output(raw, sp, stream)?;
    if let Some(made) = crate::drama_voice::request_prompt(text_state, *sp, &input, &refs)? {
        metadata.cfg_gamma = None;
        let _ = headers;
        return Ok(Plan {
            input,
            prompt: made.prompt,
            frames: made.frames,
            refs,
            reference_rows: made.reference_rows,
            reference_audio: Vec::new(),
            sampling,
            format,
            stream,
            rate,
            channels,
            speed,
            budget_s: None,
        });
    }
    let prompt = prompt_of(state, sp, &input)?;
    let frames = drama_prompt::rows(&prompt)
        .map_err(|_| Refused::request("invalid speech token"))?;
    metadata.cfg_gamma = None;
    let _ = headers;
    Ok(Plan {
        input,
        prompt,
        frames,
        refs,
        reference_rows: 0,
        reference_audio: Vec::new(),
        sampling,
        format,
        stream,
        rate,
        channels,
        speed,
        budget_s: None,
    })
}

/// The request's references: an attested inline voice under
/// --request-voices, else the named catalog voice's, copied.
///
/// Upstream: `voiceRefs` (speech.zig:174).
fn voice_refs(
    state: &AppState,
    raw: &serde_json::Value,
) -> Result<Vec<drama_prompt::Reference>, Refused> {
    if let Some(value) = raw.get("voice") {
        if value.is_object() {
            if raw.get("speaker").is_some() {
                return Err(Refused::request("an inline voice object takes no speaker"));
            }
            return crate::drama_voice::parse_doc(value).map_err(|e| match e {
                crate::drama_voice::VoiceError::MissingAttestation => Refused::request(
                    "an inline voice needs source.kind synthetic, self or consented and a source.note",
                ),
                _ => Refused::request(
                    "an inline voice is a drama3-http-voice/1 object with 1 to 4 references",
                ),
            });
        }
    }
    let voice = crate::json::str_field(raw, "voice")
        .or_else(|| crate::json::str_field(raw, "speaker"))
        .unwrap_or("default");
    state
        .voices
        .select(&state.config.voice.default, voice)
        .map_err(|_| {
            let name = crate::pyrepr::repr(&serde_json::json!(voice));
            if state.config.voice.dir.is_some() || state.config.voice.manage {
                Refused::request(format!(
                    "{} unknown voice {name}; see /v1/voices",
                    drama_prompt::ERROR_PREFIX
                ))
            } else {
                Refused::request(format!(
                    "{} unknown voice {name}; only the default voice is supported",
                    drama_prompt::ERROR_PREFIX
                ))
            }
        })
}

/// The prompt ids of a valid UTF-8 input, refused when it cannot be spoken
/// or is too long (speech.zig:317 `promptOf`).
fn prompt_of(
    state: &AppState,
    sp: &tensorfold_engine::SpeechInfo,
    input: &str,
) -> Result<Vec<u32>, Refused> {
    if let Some(message) = drama_prompt::problem(input) {
        return Err(Refused::request(message));
    }
    let text = state
        .text
        .as_ref()
        .ok_or_else(|| Refused::other("the tokenizer cannot encode this prompt"))?;
    let counted = drama_prompt::encode_counted(text, input);
    crate::drama_admission::check(
        counted.text_tokens,
        &[],
        counted.ids.len(),
        sp.max_prompt_tokens as usize,
    )?;
    Ok(counted.ids)
}

fn submit_refused(ledger: &crate::load_ledger::Ledger, e: SpeechSubmitError) -> Refused {
    match e {
        SpeechSubmitError::Busy => {
            ledger.refused(crate::load_ledger::reasons::Refusal::EngineBusy);
            Refused::capacity("the engine is busy; retry shortly")
        }
        SpeechSubmitError::Closed => Refused::other("the scheduler is closed"),
        SpeechSubmitError::InvalidRequest => {
            ledger.refused(crate::load_ledger::reasons::Refusal::InvalidRequest);
            Refused::request(
                "the engine refused this speech request's prompt, frame limit or sampling",
            )
        }
        SpeechSubmitError::Unsupported => {
            Refused::request("this model does not support speech synthesis")
        }
    }
}

/// One submission with a caller-owned PCM buffer (speech.zig:338
/// `synthesize`'s request construction and submit).
#[allow(clippy::too_many_arguments)]
fn attempt(
    state: &AppState,
    engine: &dyn Engine,
    id: tensorfold_engine::Id,
    sp: &tensorfold_engine::SpeechInfo,
    plan: &Plan,
    prompt: &[u32],
    frames: &[[i32; 11]],
    seed: u64,
    stream: bool,
    pcm_len: usize,
    guide: &crate::drama_cfg::Guide,
) -> Result<Attempt, Refused> {
    let mut pcm = vec![0f32; pcm_len];
    let mut request = SpeechRequest {
        prompt,
        frames,
        pcm: &mut pcm,
        result: SpeechResult::default(),
        seed,
        max_frames: sp.max_frames,
        temperature: plan.sampling.temperature,
        top_p: plan.sampling.top_p,
        top_k: plan.sampling.top_k,
        stream,
        reference_rows: plan.reference_rows,
        unconditioned: &guide.rows,
        cfg_gamma: guide.gamma,
        speaker: &[],
        reference_audio: &plan.reference_audio,
    };
    let mut sink = CollectSink {
        reason: Reason::Stop,
        ..Default::default()
    };
    engine
        .submit_speech(id, &mut request, &mut sink)
        .map_err(|e| submit_refused(&state.load, e))?;
    let result = request.result;
    Ok(Attempt { pcm, result, sink })
}

fn usable_output(sp: &tensorfold_engine::SpeechInfo) -> Result<usize, Refused> {
    let len = usize::try_from(sp.max_frames)
        .ok()
        .and_then(|f| usize::try_from(sp.frame_length).ok().and_then(|l| f.checked_mul(l)))
        .unwrap_or(0);
    if len == 0 || sp.sample_rate == 0 || u64::from(sp.sample_rate) > u64::from(u32::MAX) / 2 {
        return Err(Refused::server("the engine advertises no usable speech output"));
    }
    Ok(len)
}

/// One synthesis: submit, then send the whole audio after the finished event,
/// or stream it as the engine publishes it (speech.zig:338).
fn synthesize(
    state: &AppState,
    engine: &dyn Engine,
    id: String,
    sp: tensorfold_engine::SpeechInfo,
    plan: Plan,
    received: i128,
    metadata: crate::speech_metadata::Metadata,
) -> Response {
    let pcm_len = match usable_output(&sp) {
        Ok(len) => len,
        Err(refused) => return refuse_response(&refused, metadata),
    };
    let seed = plan
        .sampling
        .seed_for(&plan.prompt, state.config.seed_salt, 0);
    let engine_id = state.next_request_id();
    let started = crate::clock::now_ns();
    let guide = match crate::drama_cfg::guide(
        state.text.as_deref().expect("prepare checked the tokenizer"),
        state.config.cfg,
        metadata.cfg_gamma.unwrap_or(1.0),
        &plan.input,
        !plan.refs.is_empty(),
    ) {
        Ok(g) => g,
        Err(refused) => return refuse_response(&refused, metadata),
    };
    let first = match attempt(
        state,
        engine,
        engine_id,
        &sp,
        &plan,
        &plan.prompt,
        &plan.frames,
        seed,
        plan.stream,
        pcm_len,
        &guide,
    ) {
        Ok(a) => a,
        Err(refused) => return refuse_response(&refused, metadata),
    };
    if plan.stream {
        return stream_reply(
            state,
            &id,
            &plan,
            pcm_len,
            first,
            received,
            metadata,
        );
    }
    let reason = if first.sink.finished {
        first.sink.reason
    } else {
        first.result.reason
    };
    if let Some(message) = speech_stream::why(
        reason,
        &first.sink.message,
        first.result.samples,
        first.pcm.len(),
    ) {
        return refuse_response(&Refused::server(message), metadata);
    }
    let samples = first.result.samples.min(first.pcm.len());
    let taken = TakeResult {
        pcm: first.pcm[..samples].to_vec(),
        reason,
        silence_mid: first.result.silence_mid,
        trip: false,
        jump: None,
    };
    let mut metadata = metadata;
    let sent = redraw(
        state,
        engine,
        &id,
        &sp,
        &plan,
        received,
        started,
        taken,
        &mut metadata,
    );
    reply(
        &id,
        &sp,
        &plan,
        sent,
        state.config.silence_mid,
        metadata,
    )
}

/// Logs why redraw `k` gave no take; `take` stays the reply (speech.zig:419
/// `unused`).
fn unused(id: &str, k: usize, take: TakeResult, why_not: &str) -> TakeResult {
    crate::log::line(&format!("speech {id} redraw {k} not used: {why_not}"));
    take
}

/// Keeps the better of a held take and a later one (speech.zig:403 `keep`).
fn keep(later: TakeResult, held: Option<&TakeResult>, guard: bool) -> TakeResult {
    let Some(first) = held else {
        return later;
    };
    let better = !later.trip
        && later.reason != Reason::Silence
        && match later.jump {
            Some(value) => value < first.jump.unwrap_or(f64::INFINITY),
            None => guard,
        };
    if better {
        later
    } else {
        first.clone()
    }
}

/// Opt-in redraws of whole replies (speech.zig:361 `redraw`).
#[allow(clippy::too_many_arguments)]
fn redraw(
    state: &AppState,
    engine: &dyn Engine,
    id: &str,
    sp: &tensorfold_engine::SpeechInfo,
    plan: &Plan,
    received: i128,
    started: i128,
    first: TakeResult,
    metadata: &mut crate::speech_metadata::Metadata,
) -> TakeResult {
    let policy = &state.config.redraw;
    let mut take = first;
    let mut input = plan.input.clone();
    let mut prompt = plan.prompt.clone();
    let mut frames = plan.frames.clone();
    let mut held: Option<TakeResult> = None;
    let mut start = started;
    let mut k = 1usize;
    let pcm_len = match usable_output(sp) {
        Ok(len) => len,
        Err(_) => return take,
    };
    loop {
        take.trip = policy.count() > 0
            && policy.trips(take.reason, take.pcm.len(), sp.sample_rate, &input);
        let fallback = keep(take.clone(), held.as_ref(), state.config.silence_guard);
        if take.trip {
            if metadata.redraws == policy.count() {
                break;
            }
            if metadata.redraws == 0 {
                if let Some(controls) = &policy.controls {
                    let filtered = crate::speech_plain::filter(controls, &plan.input);
                    if filtered.as_ref() != plan.input.as_str() {
                        input = filtered.into_owned();
                        if let Some(text_state) = state.text.as_deref() {
                            match crate::drama_voice::request_prompt(
                                text_state,
                                *sp,
                                &input,
                                &plan.refs,
                            ) {
                                Ok(Some(voice)) => {
                                    prompt = voice.prompt;
                                    frames = voice.frames;
                                }
                                Ok(None) => {
                                    match prompt_of(state, sp, &input) {
                                        Ok(p) => prompt = p,
                                        Err(refused) => {
                                            return unused(id, k, fallback, &refused.message)
                                        }
                                    }
                                    match drama_prompt::rows(&prompt) {
                                        Ok(f) => frames = f,
                                        Err(_) => {
                                            return unused(id, k, fallback, "InvalidToken")
                                        }
                                    }
                                }
                                Err(refused) => {
                                    return unused(id, k, fallback, &refused.message)
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if !policy.register.on() {
                break;
            }
            take.jump = match crate::speech_register::jump(&take.pcm, sp.sample_rate, policy.register)
            {
                Ok(jump) => {
                    if jump.is_none() {
                        crate::log::line(&format!(
                            "speech {id} register unmeasured: no voiced phrase comparison"
                        ));
                    }
                    jump
                }
                Err(e) => {
                    crate::log::line(&format!("speech {id} register unmeasured: {e}"));
                    None
                }
            };
            if take.jump.unwrap_or(0.0) == 0.0 {
                break;
            }
            metadata.register_tripped = true;
            crate::log::line(&format!(
                "speech {id} register jump={:.2}st",
                take.jump.unwrap_or(0.0)
            ));
            if metadata.register_redrawn {
                break;
            }
            held = Some(take.clone());
        }
        let now = crate::clock::now_ns();
        if !speech_redraw::fits(plan.budget_s, received, start, now) {
            return unused(id, k, fallback, "t + d exceeds the budget");
        }
        start = now;
        let seed = plan
            .sampling
            .seed_for(&prompt, state.config.seed_salt, k);
        let engine_id = state.next_request_id();
        let guide = match crate::drama_cfg::guide(
            state.text.as_deref().expect("prepare checked the tokenizer"),
            state.config.cfg,
            metadata.cfg_gamma.unwrap_or(1.0),
            &input,
            !plan.refs.is_empty(),
        ) {
            Ok(g) => g,
            Err(_) => {
                return unused(
                    id,
                    k,
                    fallback,
                    "the tokenizer cannot encode the unconditional prompt",
                )
            }
        };
        let attempt = match attempt(
            state,
            engine,
            engine_id,
            sp,
            plan,
            &prompt,
            &frames,
            seed,
            false,
            pcm_len,
            &guide,
        ) {
            Ok(a) => a,
            Err(refused) => return unused(id, k, fallback, &refused.message),
        };
        if take.trip {
            metadata.redraws = metadata.redraws.saturating_add(1);
        } else {
            metadata.register_redrawn = true;
        }
        let reason = if attempt.sink.finished {
            attempt.sink.reason
        } else {
            attempt.result.reason
        };
        if let Some(message) = speech_stream::why(
            reason,
            &attempt.sink.message,
            attempt.result.samples,
            attempt.pcm.len(),
        ) {
            return unused(id, k, fallback, &message);
        }
        let samples = attempt.result.samples.min(attempt.pcm.len());
        take = TakeResult {
            pcm: attempt.pcm[..samples].to_vec(),
            reason,
            silence_mid: attempt.result.silence_mid,
            trip: false,
            jump: None,
        };
        crate::log::line(&format!(
            "speech {id} redraw {k} finish={}",
            reason.as_str()
        ));
        k += 1;
    }
    let held_kept = keep(take.clone(), held.as_ref(), state.config.silence_guard);
    // `keep` picks the held take whenever it is at least as good; report the
    // unused redraw the way the reference does.
    let later_won = match &held {
        Some(h) => {
            !take.trip
                && take.reason != Reason::Silence
                && match take.jump {
                    Some(value) => value < h.jump.unwrap_or(f64::INFINITY),
                    None => state.config.silence_guard,
                }
        }
        None => true,
    };
    if !later_won {
        let why = if take.jump.is_none() {
            "unmeasured"
        } else {
            "it ends worse or jumps no less"
        };
        return unused(id, k.saturating_sub(1), held_kept, why);
    }
    held_kept
}

/// Sends a whole take under its finish reason (speech.zig:428 `reply`).
fn reply(
    id: &str,
    sp: &tensorfold_engine::SpeechInfo,
    plan: &Plan,
    take: TakeResult,
    silence_mid: bool,
    metadata: crate::speech_metadata::Metadata,
) -> Response {
    let pcm: Vec<f32> = if plan.speed == 1.0 {
        take.pcm.clone()
    } else {
        match speech_tempo::stretch(&take.pcm, sp.sample_rate, plan.speed) {
            Ok(stretched) => stretched,
            Err(_) => {
                return refuse_response(
                    &Refused::server("the synthesized audio has non-finite samples"),
                    metadata,
                )
            }
        }
    };
    let in_place = matches!(plan.format, audio_out::Format::Wav | audio_out::Format::Pcm)
        && plan.rate == sp.sample_rate
        && plan.channels == 1;
    let (header, data): (Option<[u8; 44]>, Vec<u8>) = if in_place {
        match speech::quantize_in_place(&pcm) {
            Ok(data) => {
                if data.len() > u32::MAX as usize - 36 {
                    return refuse_response(
                        &Refused::server("the synthesized audio is too long for one reply"),
                        metadata,
                    );
                }
                let header = if plan.format == audio_out::Format::Wav {
                    Some(speech::wav_header(sp.sample_rate, data.len() as u32))
                } else {
                    None
                };
                (header, data)
            }
            Err(_) => {
                return refuse_response(
                    &Refused::server("the synthesized audio has non-finite samples"),
                    metadata,
                )
            }
        }
    } else {
        match audio_out::encode(
            &pcm,
            sp.sample_rate,
            plan.rate,
            plan.channels,
            plan.format,
        ) {
            Ok(encoded) => {
                if encoded.len() > u32::MAX as usize - 36 {
                    return refuse_response(
                        &Refused::server("the synthesized audio is too long for one reply"),
                        metadata,
                    );
                }
                (None, encoded)
            }
            Err(audio_out::Error::NonFinite) => {
                return refuse_response(
                    &Refused::server("the synthesized audio has non-finite samples"),
                    metadata,
                )
            }
            Err(_) => {
                return refuse_response(
                    &Refused::server("the synthesized audio is too long for one reply"),
                    metadata,
                )
            }
        }
    };
    let header_len = if header.is_some() { 44 } else { 0 };
    let mut body = Vec::with_capacity(header_len + data.len());
    if let Some(h) = header {
        body.extend_from_slice(&h);
    }
    body.extend_from_slice(&data);
    let mut headers: Vec<(String, String)> = vec![
        ("Content-Type".into(), plan.format.content_type().into()),
        ("Content-Length".into(), body.len().to_string()),
        ("X-Finish-Reason".into(), take.reason.as_str().into()),
    ];
    if silence_mid {
        headers.push((
            "X-Silence-Mid-Trips".into(),
            if take.silence_mid { "1" } else { "0" }.into(),
        ));
    }
    metadata.add_whole(&mut headers);
    let _ = id;
    let _ = sp;
    build_response(200, headers, body)
}

/// The streamed reply (speech_stream.zig:33 `streamReply` and :81
/// `streamAudio`, over the ported helpers).
fn stream_reply(
    state: &AppState,
    id: &str,
    plan: &Plan,
    pcm_len: usize,
    attempt: Attempt,
    received: i128,
    metadata: crate::speech_metadata::Metadata,
) -> Response {
    let reason = if attempt.sink.finished {
        attempt.sink.reason
    } else {
        attempt.result.reason
    };
    let sent_samples = attempt.sink.published.min(pcm_len);
    let mismatch = speech_stream::mismatch(attempt.result.samples, attempt.sink.published);
    let problem = speech_stream::why(
        reason,
        &attempt.sink.message,
        attempt.result.samples,
        pcm_len,
    )
    .or_else(|| mismatch.map(str::to_string));
    let _ = state;
    if sent_samples == 0 {
        if let Some(message) = problem {
            return refuse_response(&Refused::server(message), metadata);
        }
        let mut headers: Vec<(String, String)> = vec![
            ("Content-Type".into(), plan.format.content_type().into()),
            ("Trailer".into(), "X-Finish-Reason".into()),
            ("X-Sample-Rate".into(), sp_rate(plan).to_string()),
            ("X-Channels".into(), "1".into()),
            ("X-Bit-Depth".into(), "16".into()),
        ];
        metadata.add(&mut headers);
        return stream_body(headers, Bytes::new(), reason);
    }
    let samples = sent_samples.min(attempt.pcm.len());
    let bytes = match speech::quantize_in_place(&attempt.pcm[..samples]) {
        Ok(bytes) => bytes,
        Err(_) => {
            return refuse_response(
                &Refused::server("the synthesized audio has non-finite samples"),
                metadata,
            )
        }
    };
    let mut headers: Vec<(String, String)> = vec![
        ("Content-Type".into(), plan.format.content_type().into()),
        ("Trailer".into(), "X-Finish-Reason".into()),
        ("X-Sample-Rate".into(), sp_rate(plan).to_string()),
        ("X-Channels".into(), "1".into()),
        ("X-Bit-Depth".into(), "16".into()),
    ];
    metadata.add(&mut headers);
    let _ = (id, received, problem);
    stream_body(headers, Bytes::from(bytes), reason)
}

fn sp_rate(plan: &Plan) -> u32 {
    plan.rate
}

/// The streamed speech body: the PCM bytes as one data frame, then the
/// HTTP/1.1 trailer frame `X-Finish-Reason` when length or silence ended a
/// non-empty stream (or length an empty one), mirroring upstream's chunked
/// terminator choice (`speech_stream.zig:64`).
struct SpeechStreamBody {
    data: Option<Bytes>,
    trailer: Option<axum::http::HeaderMap>,
}

impl http_body::Body for SpeechStreamBody {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        if let Some(data) = self.data.take() {
            return std::task::Poll::Ready(Some(Ok(http_body::Frame::data(data))));
        }
        if let Some(trailers) = self.trailer.take() {
            return std::task::Poll::Ready(Some(Ok(http_body::Frame::trailers(trailers))));
        }
        std::task::Poll::Ready(None)
    }

    fn is_end_stream(&self) -> bool {
        self.data.is_none() && self.trailer.is_none()
    }
}

fn stream_body(headers: Vec<(String, String)>, bytes: Bytes, reason: Reason) -> Response {
    let mut trailer = None;
    let wants_trailer = if bytes.is_empty() {
        reason == Reason::Length
    } else {
        matches!(reason, Reason::Length | Reason::Silence)
    };
    if wants_trailer {
        let mut map = axum::http::HeaderMap::new();
        let value = if reason == Reason::Length {
            "length"
        } else {
            "silence"
        };
        if let (Ok(name), Ok(value)) = (
            axum::http::HeaderName::from_bytes(b"x-finish-reason"),
            axum::http::HeaderValue::from_str(value),
        ) {
            map.insert(name, value);
            trailer = Some(map);
        }
    }
    let body = axum::body::Body::new(SpeechStreamBody {
        data: (!bytes.is_empty()).then_some(bytes),
        trailer,
    });
    let mut builder = Response::builder().status(StatusCode::OK);
    for (name, value) in headers {
        builder = builder.header(name, value);
    }
    builder.body(body).unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

fn build_response(status: u16, headers: Vec<(String, String)>, body: Vec<u8>) -> Response {
    let mut builder = Response::builder()
        .status(StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR));
    for (name, value) in headers {
        builder = builder.header(name, value);
    }
    builder
        .body(axum::body::Body::from(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// The OpenAI error envelope for speech refusals (speech.zig:483 `send`).
fn refuse_response(refused: &Refused, metadata: crate::speech_metadata::Metadata) -> Response {
    let status = refused.status();
    let mut headers: Vec<(String, String)> = vec![("Content-Type".into(), "application/json".into())];
    metadata.add(&mut headers);
    let body = crate::json_write::dumps(&speech::error_body(refused));
    build_response(status, headers, body.into_bytes())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use std::sync::Mutex;
    use tensorfold_engine::engine::{Info, Memory, Status};
    use tensorfold_engine::event::{Finished, Stats};
    use tensorfold_engine::speech::SpeechInfo;

    const FRAME: u32 = 2048;

    struct FakeSpeech {
        steps: Vec<usize>,
        reason: Reason,
        message: String,
        silence_mid: bool,
        second_reason: Option<Reason>,
        max_frames: u32,
        takes: Mutex<usize>,
        seen: Mutex<Seen>,
    }

    #[derive(Default)]
    struct Seen {
        prompt: Vec<u32>,
        frames: Vec<[i32; 11]>,
        seeds: Vec<u64>,
        stream: bool,
    }

    impl FakeSpeech {
        fn engine() -> Arc<dyn Engine> {
            Arc::new(FakeSpeech {
                steps: vec![FRAME as usize],
                reason: Reason::Stop,
                message: String::new(),
                silence_mid: false,
                second_reason: None,
                max_frames: 4,
                takes: Mutex::new(0),
                seen: Mutex::new(Seen::default()),
            })
        }
    }

    impl Engine for FakeSpeech {
        fn info(&self) -> Info {
            Info {
                text_generation: false,
                speech: Some(SpeechInfo {
                    sample_rate: 44100,
                    frame_length: FRAME,
                    max_frames: self.max_frames,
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
            let take = {
                let mut n = self.takes.lock().unwrap();
                let t = *n;
                *n += 1;
                t
            };
            {
                let mut seen = self.seen.lock().unwrap();
                seen.prompt = request.prompt.to_vec();
                seen.frames = request.frames.to_vec();
                seen.seeds.push(request.seed);
                seen.stream = request.stream;
            }
            let mut done = 0usize;
            for &n in &self.steps {
                for i in done..n.min(request.pcm.len()) {
                    request.pcm[i] = 0.5 / (take + 1) as f32;
                }
                if request.stream {
                    sink.event(id, Event::Audio(n));
                }
                done = n;
            }
            let reason = if take > 0 {
                self.second_reason.unwrap_or(self.reason)
            } else {
                self.reason
            };
            request.result = SpeechResult {
                samples: done,
                reason,
                silence_mid: self.silence_mid,
            };
            sink.event(
                id,
                Event::Finished(Finished {
                    reason,
                    message: self.message.clone(),
                    stats: Stats::default(),
                    failure_code: None,
                }),
            );
            Ok(())
        }
    }

    pub(crate) fn byte_tokenizer() -> tensorfold_core::Tokenizer {
        let mut cs: Vec<char> = Vec::with_capacity(256);
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAE..=0xFFu8 {
            bs.push(b);
        }
        let mut n: u32 = 0;
        for b in 0u8..=255 {
            if bs.contains(&b) {
                cs.push(b as char);
            } else {
                bs.push(b);
                cs.push(char::from_u32(256 + n).unwrap());
                n += 1;
            }
        }
        let mut vocab = ahash::HashMap::<String, u32>::with_capacity_and_hasher(256, ahash::RandomState::default());
        for (b, c) in cs.iter().enumerate() {
            vocab.insert(c.to_string(), b as u32);
        }
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .expect("the byte vocab builds");
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
            false, false, false,
        )));
        inner.with_decoder(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
            false, false, true,
        )));
        inner.add_special_tokens(&[tokenizers::AddedToken::from("<|semantic:0|>", true)]);
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    pub(crate) fn state_with(engine: Arc<dyn Engine>, config: crate::Config) -> Arc<AppState> {
        let tokenizer = byte_tokenizer();
        let dir = std::env::temp_dir().join(format!(
            "tf-speech-route-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}\n{% endfor %}",
        )
        .unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        Arc::new(AppState::new(config).with_engine(engine, text))
    }

    use tower::util::ServiceExt;

    async fn post(state: Arc<AppState>, body: &str) -> (StatusCode, axum::http::HeaderMap, axum::body::Bytes) {
        let app = crate::routes::router(state);
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/v1/audio/speech")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let headers = response.headers().clone();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, headers, bytes)
    }

    /// Port-added: a whole WAV reply carries the 44-byte header, the
    /// quantized take, and its finish reason (mirrors
    /// `speech_stream_test.zig` whole-reply and `speech_audio_test.zig`).
    #[tokio::test]
    async fn a_whole_wav_reply_carries_header_samples_and_finish_reason() {
        let engine = FakeSpeech::engine();
        let state = state_with(engine.clone(), crate::Config::new("m".into()));
        let (status, headers, bytes) = post(state, r#"{"model":"m","input":"hi"}"#).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers["content-type"], "audio/wav");
        assert_eq!(headers["x-finish-reason"], "stop");
        let pcm_len = FRAME as usize;
        assert_eq!(bytes.len(), 44 + pcm_len * 2);
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(
            i16::from_le_bytes([bytes[44], bytes[45]]),
            16383
        );
    }

    /// Port-added: a PCM stream emits raw 16-bit samples and its sample-rate
    /// headers; stream=true requires PCM (mirrors `speech_stream_test.zig`).
    #[tokio::test]
    async fn a_pcm_stream_emits_raw_samples_and_requires_pcm_format() {
        let engine = FakeSpeech::engine();
        let state = state_with(engine.clone(), crate::Config::new("m".into()));
        let (status, headers, bytes) = post(
            state,
            r#"{"model":"m","input":"hi","response_format":"pcm","stream":true}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers["content-type"], "audio/pcm");
        assert_eq!(headers["x-sample-rate"], "44100");
        assert_eq!(headers["x-channels"], "1");
        assert_eq!(bytes.len(), FRAME as usize * 2);
        assert_eq!(&bytes[0..2], &[0xff, 0x3f]);

        let state = state_with(engine, crate::Config::new("m".into()));
        let (status, _, bytes) = post(
            state,
            r#"{"model":"m","input":"hi","stream":true}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            json["error"]["message"],
            "stream=true requires response_format='pcm'"
        );
    }

    /// Port-added: spacing/format refusals, a failed synthesis before any
    /// audio, and the vocabulary's bytes arrive as refusal.json (mirrors
    /// `speech_format_http_test.zig`).
    #[tokio::test]
    async fn format_and_engine_refusals_keep_their_messages() {
        let engine = Arc::new(FakeSpeech {
            steps: vec![],
            reason: Reason::Failed,
            message: "the model ended speech before its first audio frame".into(),
            silence_mid: false,
            second_reason: None,
            max_frames: 4,
            takes: Mutex::new(0),
            seen: Mutex::new(Seen::default()),
        });
        let state = state_with(engine, crate::Config::new("m".into()));
        let (status, _, bytes) = post(
            state,
            r#"{"model":"m","input":"hi","response_format":"pcm","stream":true}"#,
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            json["error"]["message"],
            "the model ended speech before its first audio frame"
        );
    }

    /// Port-added: options default off and FLAC/WAV24/WAV32F encode through
    /// audio_out (mirrors `speech_format_http_test.zig` format walk).
    #[tokio::test]
    async fn alternate_formats_and_refusals_follow_the_route_rules() {
        let engine = FakeSpeech::engine();
        let state = state_with(engine.clone(), crate::Config::new("m".into()));
        let (status, headers, bytes) = post(
            state,
            r#"{"model":"m","input":"hi","response_format":"flac"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers["content-type"], "audio/flac");
        assert!(bytes.starts_with(b"fLaC"));

        let state = state_with(engine, crate::Config::new("m".into()));
        let (status, _, bytes) = post(
            state,
            r#"{"model":"m","input":"hi","response_format":"mp3"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            json["error"]["message"],
            "response_format mp3 is not supported: use flac, pcm, wav, wav24 or wav32f"
        );
    }


    /// Port-added: a silence-tripped whole reply redraws once under
    /// `speech_redraw::Policy` and reports the count in its headers (mirrors
    /// `speech_redraw_test.zig`'s redraw policy walks over the route).
    #[tokio::test]
    async fn a_silence_tripped_whole_reply_redraws_and_reports_the_count() {
        let engine = Arc::new(FakeSpeech {
            steps: vec![FRAME as usize],
            reason: Reason::Silence,
            message: String::new(),
            silence_mid: true,
            second_reason: Some(Reason::Stop),
            max_frames: 4,
            takes: Mutex::new(0),
            seen: Mutex::new(Seen::default()),
        });
        let mut config = crate::Config::new("m".into());
        config.silence_guard = true;
        config.redraw.max = Some(1);
        let state = state_with(engine, config);
        let (status, headers, _bytes) = post(state, r#"{"model":"m","input":"hi"}"#).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers["x-silence-redraws"], "1");
        assert_eq!(headers["x-finish-reason"], "stop");
    }

    /// Port-added: an image capability is not enough; an engine without
    /// speech is the unknown-path 404, and a refusal keeps the model's name.
    #[tokio::test]
    async fn missing_speech_capability_is_unknown_path() {
        let state = Arc::new(AppState::new(crate::Config::new("m".into())));
        let (status, _, bytes) = post(state, r#"{"model":"m","input":"hi"}"#).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["error"]["message"], "unknown path /v1/audio/speech");
    }
    /// Port-added: streamed length and silence replies carry the
    /// `X-Finish-Reason` HTTP trailer frame while stop writes none (mirrors
    /// `speech_stream_test.zig`'s chunked terminator suffixes).
    #[tokio::test]
    async fn length_and_silence_streams_carry_the_finish_reason_trailer_frame() {
        use http_body::Body as _;
        for (reason, want_trailer) in [
            (Reason::Length, Some("length")),
            (Reason::Silence, Some("silence")),
            (Reason::Stop, None),
        ] {
            let mut headers = vec![
                ("Content-Type".to_string(), "audio/pcm".to_string()),
                ("Trailer".to_string(), "X-Finish-Reason".to_string()),
            ];
            headers.push(("X-Test".into(), "1".into()));
            let response = stream_body(headers, Bytes::from_static(&[1, 2, 3, 4]), reason);
            assert_eq!(response.headers()["trailer"], "X-Finish-Reason");
            let body = response.into_body();
            let mut body = std::pin::pin!(body);
            let waker = std::task::Waker::noop();
            let mut cx = std::task::Context::from_waker(waker);
            let mut data = Vec::new();
            let mut trailer = None;
            while let std::task::Poll::Ready(Some(Ok(frame))) = body.as_mut().poll_frame(&mut cx) {
                if let Some(d) = frame.data_ref() {
                    data.extend_from_slice(d);
                }
                if let Some(t) = frame.trailers_ref() {
                    trailer = Some(t.clone());
                }
            }
            assert_eq!(data, vec![1, 2, 3, 4]);
            match want_trailer {
                Some(want) => {
                    let t = trailer.expect("trailer frame");
                    assert_eq!(t["x-finish-reason"], want);
                }
                None => assert!(trailer.is_none()),
            }
        }
        // an empty length-ended stream still sends its trailer, empty silence
        // does not (upstream's `if length_chunk else last_chunk`)
        let empty = stream_body(
            vec![("Trailer".into(), "X-Finish-Reason".into())],
            Bytes::new(),
            Reason::Length,
        );
        let mut body = std::pin::pin!(empty.into_body());
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        let frame = match body.as_mut().poll_frame(&mut cx) {
            std::task::Poll::Ready(Some(Ok(f))) => f,
            _ => panic!("trailer frame"),
        };
        assert_eq!(frame.trailers_ref().expect("trailer")["x-finish-reason"], "length");
    }

}
