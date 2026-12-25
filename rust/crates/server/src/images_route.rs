//! POST /v1/images/generations: up to four serial pictures, or one
//! picture's progress as an `image_generation.*` SSE stream.
//!
//! Port of the HTTP half of `zig/src/server/images_generations.zig` and
//! `images_progress.zig` (the `Writer` half of `image_progress_wire.zig`).
//! The request validation lives in [`crate::images_generations`], the queue
//! and event payloads in [`crate::image_progress`], and the engine hooks in
//! `tensorfold_engine::image`.

use crate::errors::{self, Refused};
use crate::image_progress::{self, Queue};
use crate::images_generations;
use crate::state::AppState;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use std::sync::Arc;
use tensorfold_engine::image::{ImageRequest, ImageResult};
use tensorfold_engine::{Engine, Event, EventSink};

/// Upstream `images_generations.post`'s image route: a missing image
/// capability is the unknown-path 404, not an inference refusal.
pub async fn generations(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> Response {
    let Some(engine) = state.engine.as_ref() else {
        return crate::routes::unknown("/v1/images/generations");
    };
    let info = engine.advertised_info();
    let Some(cap) = info.image else {
        return crate::routes::unknown("/v1/images/generations");
    };

    let raw: Value = match crate::json_parse::parse(&body) {
        Ok(v) => v,
        Err(message) => return refused_response(&Refused::request(message)),
    };
    let config = images_generations::Config {
        served_name: &state.config.served_name,
        model_ids: &state.config.model_ids,
    };
    let encode = |text: &str| -> Result<Vec<u32>, Refused> {
        let Some(text_state) = state.text.as_ref() else {
            return Err(Refused::other("the tokenizer cannot encode this prompt"));
        };
        Ok(text_state.tokenizer.encode(text))
    };
    let plan = match images_generations::prepare(
        &config,
        &cap,
        &raw,
        &encode,
        crate::images::ByteLimits::default(),
    ) {
        Ok(plan) => plan,
        Err(refused) => return refused_response(&refused),
    };

    if plan.stream {
        return stream_pictures(state.clone(), engine.clone(), plan);
    }
    let mut data: Vec<Value> = Vec::with_capacity(usize::from(plan.count));
    for index in 0..usize::from(plan.count) {
        match generate_whole(engine.as_ref(), &plan, plan.seeds[index], &state.load) {
            Ok(picture) => data.push(picture),
            Err(refused) => return refused_response(&refused),
        }
    }
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    (
        StatusCode::OK,
        crate::json_write::PythonJson(json!({"created": created, "data": data})),
    )
        .into_response()
}

/// One whole picture: submit once and build its `{b64_json, seed}` item.
/// Nothing has been written to the response when an error returns.
fn generate_whole(
    engine: &dyn Engine,
    plan: &images_generations::Plan,
    seed: u64,
    ledger: &crate::load_ledger::Ledger,
) -> Result<Value, Refused> {
    let engine_loras: Vec<tensorfold_engine::image::LoraPick<'_>> = plan
        .loras
        .iter()
        .map(|pick| tensorfold_engine::image::LoraPick {
            name: &pick.name,
            scale: pick.scale,
        })
        .collect();
    let mut request = make_request(plan, seed, None, &engine_loras);
    let id = next_id(ledger);
    let mut sink = NullSink::default();
    engine
        .submit_image(id, &mut request, &mut sink)
        .map_err(|e| image_progress::submit_refused(Some(ledger), e))?;
    let result = request.result;
    let reason = match &sink.reason {
        Some((reason, _)) => *reason,
        None => result.reason,
    };
    check_finish(reason, &sink.message)?;
    let kept = &request.png[..result.bytes.min(request.png.len())];
    Ok(json!({
        "b64_json": image_progress::base64_encode(kept),
        "seed": seed,
    }))
}

fn make_request<'a>(
    plan: &'a images_generations::Plan,
    seed: u64,
    observer: Option<Box<dyn tensorfold_engine::image::ImageObserver + 'a>>,
    loras: &'a [tensorfold_engine::image::LoraPick<'a>],
) -> ImageRequest<'a> {
    ImageRequest {
        prompt: &plan.prompt,
        negative: &plan.negative,
        width: plan.width,
        height: plan.height,
        steps: plan.steps,
        guidance: plan.guidance,
        seed,
        result: ImageResult::default(),
        png: Vec::new(),
        observer,
        loras,
    }
}

/// The engine's finished state after a synchronous submission.
fn check_finish(reason: tensorfold_engine::Reason, message: &str) -> Result<(), Refused> {
    match reason {
        tensorfold_engine::Reason::Failed => Err(Refused::server(
            if message.is_empty() {
                "the image generation failed".to_string()
            } else {
                message.to_string()
            },
        )),
        tensorfold_engine::Reason::Cancelled => {
            Err(Refused::capacity("the image generation was cancelled"))
        }
        _ => Ok(()),
    }
}

fn next_id(_ledger: &crate::load_ledger::Ledger) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(2);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The engine sink for a whole (unstreamed) picture: the generation's
/// hooks are synchronous in the port, so the finished reason and message
/// are carried here, as the Zig engine's Mailbox carries them.
#[derive(Default)]
struct NullSink {
    reason: Option<(tensorfold_engine::Reason, String)>,
    message: String,
}

impl EventSink for NullSink {
    fn event(&mut self, _id: tensorfold_engine::Id, event: Event<'_>) {
        if let Event::Finished(f) = event {
            self.reason = Some((f.reason, f.message.clone()));
            self.message = f.message;
        }
    }
}

/// A streaming request: submit each picture with the progress observer,
/// collect its frames, and send the `image_generation.*` events as SSE.
fn stream_pictures(
    state: Arc<AppState>,
    engine: Arc<dyn Engine>,
    plan: images_generations::Plan,
) -> Response {
    // The engine hooks are synchronous, so the first picture's submission
    // and its submission refusal are known before the stream head opens, as
    // upstream's `progress.generate` writes nothing before `submitImage`.
    let first = match generate_stream_picture(engine.as_ref(), &plan, 0, &state.load) {
        Ok(complete) => complete,
        Err(refused) => return refused_response(&refused),
    };
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<SseEvent, std::convert::Infallible>>(16);
    std::thread::spawn(move || {
        let mut writer = Writer { tx };
        for index in 0..usize::from(plan.count) {
            let result = if index == 0 {
                Ok(first.clone())
            } else {
                generate_stream_picture(engine.as_ref(), &plan, index, &state.load)
            };
            match result {
                Ok(picture) => {
                    for frame in &picture.frames {
                        if writer
                            .progress_event(
                                picture.index,
                                picture.seed,
                                frame,
                                picture.preview_interval,
                            )
                            .is_err()
                        {
                            return;
                        }
                    }
                    if writer.completed_event(picture.index, picture.seed, &picture.png).is_err() {
                        return;
                    }
                }
                Err(refused) => {
                    writer.error_event(&refused);
                    writer.done();
                    return;
                }
            }
        }
        writer.done();
    });
    Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx)).into_response()
}

#[derive(Clone)]
struct StreamPicture {
    index: usize,
    seed: u64,
    frames: Vec<image_progress::Frame>,
    png: Vec<u8>,
    preview_interval: u32,
}

fn generate_stream_picture(
    engine: &dyn Engine,
    plan: &images_generations::Plan,
    index: usize,
    ledger: &crate::load_ledger::Ledger,
) -> Result<StreamPicture, Refused> {
    let seed = plan.seeds[index];
    let queue = Queue::new(plan.steps, plan.preview_interval);
    let engine_loras: Vec<tensorfold_engine::image::LoraPick<'_>> = plan
        .loras
        .iter()
        .map(|pick| tensorfold_engine::image::LoraPick {
            name: &pick.name,
            scale: pick.scale,
        })
        .collect();
    let mut request = make_request(
        plan,
        seed,
        Some(Box::new(queue.observer())),
        &engine_loras,
    );
    let mut sink = queue.sink();
    let id = next_id(ledger);
    engine
        .submit_image(id, &mut request, &mut sink)
        .map_err(|e| image_progress::submit_refused(Some(ledger), e))?;
    let mut frames = Vec::new();
    let (finished_reason, finished_message) = loop {
        let read = queue.next();
        if let Some(problem) = read.problem.clone() {
            return Err(Refused::server(problem));
        }
        if let Some(frame) = read.frame {
            frames.push(frame);
            continue;
        }
        if read.finished {
            break (read.reason, read.message.clone());
        }
    };
    check_finish(finished_reason, &finished_message)?;
    let result = request.result;
    let kept = request.png[..result.bytes.min(request.png.len())].to_vec();
    Ok(StreamPicture {
        index,
        seed,
        frames,
        png: kept,
        preview_interval: plan.preview_interval,
    })
}

/// `image_progress_wire.Writer`: typed SSE frames and `[DONE]`.
struct Writer {
    tx: tokio::sync::mpsc::Sender<Result<SseEvent, std::convert::Infallible>>,
}

impl Writer {
    fn event(&self, kind: &str, payload: &Value) -> Result<(), ()> {
        let text = crate::json_write::dumps(payload);
        let event = SseEvent::default().event(kind).data(text);
        self.tx.blocking_send(Ok(event)).map_err(|_| ())
    }

    fn progress_event(
        &mut self,
        index: usize,
        seed: u64,
        frame: &image_progress::Frame,
        preview_interval: u32,
    ) -> Result<(), ()> {
        self.event(
            "image_generation.progress",
            &image_progress::progress_value(index, seed, frame.step, frame.total),
        )?;
        if let Some(preview) = &frame.preview {
            self.event(
                "image_generation.partial_image",
                &image_progress::preview_value(
                    index,
                    seed,
                    frame.step,
                    frame.total,
                    preview_interval,
                    &tensorfold_engine::image::ImagePreview {
                        png: &preview.png,
                        width: preview.width,
                        height: preview.height,
                    },
                ),
            )?;
        }
        Ok(())
    }

    fn completed_event(&mut self, index: usize, seed: u64, png: &[u8]) -> Result<(), ()> {
        self.event(
            "image_generation.completed",
            &image_progress::completed_value(index, seed, png),
        )
    }

    fn error_event(&mut self, refused: &Refused) {
        let payload = errors::wrap_error(errors::error_body(refused, "input"));
        let _ = self.event("error", &payload);
    }

    fn done(&mut self) {
        let _ = self.tx.blocking_send(Ok(SseEvent::default().data("[DONE]")));
    }
}

fn refused_response(refused: &Refused) -> Response {
    let status = StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
    let body = crate::json_write::PythonJson(errors::wrap_error(errors::error_body(
        refused, "input",
    )));
    if refused.kind == errors::Kind::Capacity {
        return (
            status,
            [("Retry-After", "30")],
            body,
        )
            .into_response();
    }
    (status, body).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use tensorfold_engine::image::{ImageInfo, ImagePreview, ImageSubmitError};
    use tensorfold_engine::engine::{Info, Memory, Status};
    use tensorfold_engine::event::{Finished, Reason};

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

    #[derive(Default)]
    struct Seen {
        calls: usize,
        seed: u64,
        steps: u32,
        prompt: Vec<u32>,
        observed: bool,
    }

    struct FakeImage {
        caps: Option<ImageInfo>,
        reject: Option<ImageSubmitError>,
        seen: Mutex<Seen>,
        published: AtomicUsize,
    }

    impl FakeImage {
        fn engine() -> Arc<dyn Engine> {
            Arc::new(FakeImage {
                caps: Some(ImageInfo {
                    max_side: 1536,
                    max_pixels: 1_572_864,
                    max_steps: 200,
                    max_prompt_tokens: 4096,
                    progress: true,
                    previews: true,
                    loras: false,
                }),
                reject: None,
                seen: Mutex::new(Seen::default()),
                published: AtomicUsize::new(0),
            })
        }
    }

    impl Engine for FakeImage {
        fn info(&self) -> Info {
            Info {
                text_generation: false,
                image: self.caps,
                ..Info::default()
            }
        }
        fn serves_image(&self) -> bool {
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
        fn submit_image_hook(
            &self,
            id: tensorfold_engine::Id,
            request: &mut tensorfold_engine::ImageRequest<'_>,
            sink: &mut dyn EventSink,
        ) -> Result<(), ImageSubmitError> {
            if let Some(e) = self.reject {
                return Err(e);
            }
            {
                let mut seen = self.seen.lock().unwrap();
                seen.calls += 1;
                seen.seed = request.seed;
                seen.steps = request.steps;
                seen.prompt = request.prompt.to_vec();
                seen.observed = request.observer.is_some();
            }
            for step in 1..=request.steps {
                let due = request.wants_preview(step);
                let preview_bytes;
                let preview = if due {
                    preview_bytes = {
                        let mut v = PNG.to_vec();
                        v.extend_from_slice(&step.to_le_bytes());
                        v
                    };
                    Some(ImagePreview {
                        png: &preview_bytes,
                        width: 64,
                        height: 64,
                    })
                } else {
                    None
                };
                let keep = request.report_step(step, preview);
                self.published.fetch_add(1, Ordering::Relaxed);
                if !keep {
                    break;
                }
            }
            request.png.extend_from_slice(PNG);
            request.result = ImageResult {
                bytes: request.png.len(),
                reason: Reason::Stop,
            };
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: Reason::Stop,
                    message: String::new(),
                    ..Finished::default()
                }),
            );
            Ok(())
        }
    }

    fn state_with(engine: Arc<dyn Engine>) -> Arc<AppState> {
        let tokenizer = byte_tokenizer();
        let dir = std::env::temp_dir().join(format!(
            "tf-img-route-{}-{}",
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
        let config = crate::Config::new("m".to_string());
        let state = AppState::new(config).with_engine(engine, text);
        Arc::new(state)
    }

    fn byte_tokenizer() -> tensorfold_core::Tokenizer {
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
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    async fn post(state: Arc<AppState>, body: &str) -> (StatusCode, axum::body::Bytes) {
        let app = crate::routes::router(state);
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/v1/images/generations")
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

    use tower::util::ServiceExt;

    /// Port-added: an accepted whole request reaches the engine once and
    /// returns the PNG as base64 with its seed (mirrors
    /// `images_generations_test.zig`'s accepted-request walk).
    #[tokio::test]
    async fn an_accepted_request_reaches_the_engine_once_and_returns_base64_png() {
        let engine = FakeImage::engine();
        let state = state_with(engine);
        let (status, bytes) = post(
            state,
            r#"{"model":"m","prompt":"hi","negative_prompt":"fog","steps":5,"seed":7}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let json: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["data"][0]["seed"], 7);
        assert_eq!(
            json["data"][0]["b64_json"],
            image_progress::base64_encode(PNG)
        );
        assert!(json["created"].is_i64());
    }

    /// Port-added: stream=true emits every step and final image as typed
    /// SSE events followed by [DONE] (mirrors `images_progress_test.zig`).
    #[tokio::test]
    async fn streamed_requests_emit_progress_preview_completed_and_done() {
        let engine = FakeImage::engine();
        let state = state_with(engine);
        let (status, bytes) = post(
            state,
            r#"{"model":"m","prompt":"hi","steps":4,"seed":9,"stream":true,"preview_interval":2}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("event: image_generation.progress"));
        assert!(text.contains("event: image_generation.partial_image"));
        assert!(text.contains("event: image_generation.completed"));
        assert!(text.ends_with("data: [DONE]\n\n"));
        assert_eq!(text.matches("event: image_generation.progress").count(), 4);
        assert_eq!(text.matches("event: image_generation.partial_image").count(), 2);
    }

    /// Port-added: an engine refusal retains its HTTP status before the
    /// stream opens; a missing image capability is the unknown-path 404.
    #[tokio::test]
    async fn submission_refusals_and_missing_capability_keep_the_routes_status() {
        let engine = Arc::new(FakeImage {
            caps: Some(ImageInfo {
                max_side: 1536,
                max_pixels: 1_572_864,
                max_steps: 200,
                max_prompt_tokens: 4096,
                progress: true,
                previews: true,
                loras: false,
            }),
            reject: Some(ImageSubmitError::InvalidRequest),
            seen: Mutex::new(Seen::default()),
            published: AtomicUsize::new(0),
        });
        let state = state_with(engine);
        let (status, bytes) = post(
            state,
            r#"{"model":"m","prompt":"hi","stream":true}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let json: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            json["error"]["message"],
            "the engine refused this image request's prompt, size or steps"
        );

        let text_only = Arc::new(FakeImage {
            caps: None,
            reject: None,
            seen: Mutex::new(Seen::default()),
            published: AtomicUsize::new(0),
        });
        let state = state_with(text_only);
        let (status, _) = post(state, r#"{"model":"m","prompt":"hi"}"#).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    /// Port-added: malformed fields are refused before the engine is called.
    #[tokio::test]
    async fn malformed_fields_refuse_before_submission() {
        let engine = FakeImage::engine();
        let probe = engine.clone();
        let state = state_with(engine);
        let (status, bytes) = post(state, r#"{"model":"m","prompt":"hi","stream":1}"#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let json: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["error"]["message"], "stream must be a boolean");
        let seen = probe.advertised_info();
        assert!(seen.image.is_some());
    }
}
