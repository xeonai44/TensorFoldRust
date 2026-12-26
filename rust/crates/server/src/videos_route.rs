//! POST /v1/videos and its job reads, artifact, cancel and delete routes.
//!
//! Port of `zig/src/server/videos_generations.zig`'s HTTP surface over the
//! ported `videos_generations::prepare` validation, `video_jobs_types`
//! routing rules and [`crate::video_jobs::Manager`].

use crate::errors::{self, Kind, Refused};
use crate::state::AppState;
use crate::video_jobs::{Content, Start};
use crate::video_jobs_types::{route, Deleted};
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use std::sync::Arc;
use tensorfold_engine::video::VideoInfo;
use tensorfold_engine::Engine;

fn capability(state: &AppState) -> Option<(Arc<dyn Engine>, VideoInfo)> {
    let engine = state.engine.clone()?;
    let cap = engine.advertised_info().video?;
    Some((engine, cap))
}

fn owner_of(state: &AppState, headers: &HeaderMap) -> Option<[u8; 32]> {
    state.auth.key_digest(headers)
}

/// POST /v1/videos (videos_generations.zig:94 `post`).
pub async fn create(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if state.config.confidential {
        return problem(
            403,
            "permission_error",
            "confidential",
            "this server is --confidential and keeps no video jobs",
        );
    }
    let Some((engine, cap)) = capability(&state) else {
        return problem(
            501,
            "server_error",
            "video_not_supported",
            "this server does not serve video generation",
        );
    };
    let raw: Value = match crate::json_parse::parse(&body) {
        Ok(v) => v,
        Err(message) => return refused_response(&Refused::request(message)),
    };
    let config = crate::videos_generations::Config {
        served_name: &state.config.served_name,
        model_ids: &state.config.model_ids,
    };
    let encode = |text: &str| -> Result<Vec<u32>, Refused> {
        let Some(text_state) = state.text.as_ref() else {
            return Err(Refused::other("the tokenizer cannot encode this prompt"));
        };
        Ok(text_state.tokenizer.encode(text))
    };
    let spec = match crate::videos_generations::prepare(&config, &cap, &raw, &encode) {
        Ok(spec) => spec,
        Err(refused) => return refused_response(&refused),
    };
    let owner = owner_of(&state, &headers);
    match state.video_jobs.start(engine, spec, owner) {
        Start::Queued(job) => {
            let job_id = job.get("id").and_then(Value::as_str).unwrap_or("").to_string();
            let location = format!("/v1/videos/{job_id}");
            let body = crate::json_write::dumps(&job);
            (
                StatusCode::ACCEPTED,
                [
                    ("content-type".to_string(), "application/json".to_string()),
                    ("Location".to_string(), location),
                    ("Retry-After".to_string(), "1".to_string()),
                ],
                body,
            )
                .into_response()
        }
        Start::Full(why) => problem_with_retry(
            503,
            "rate_limit_error",
            "video_queue_full",
            why,
        ),
        Start::Closed => problem_with_retry(
            503,
            "rate_limit_error",
            "video_unavailable",
            "the server is restarting",
        ),
        Start::Unavailable(why) => problem(503, "server_error", "video_unavailable", why),
    }
}

/// GET /v1/videos/{id} (videos_generations.zig:117 `get`).
pub async fn status(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if state.engine.is_none() {
        return not_found();
    }
    match state.video_jobs.poll(&id, owner_of(&state, &headers)) {
        Some(job) => (StatusCode::OK, crate::json_write::PythonJson(job)).into_response(),
        None => not_found(),
    }
}

/// GET /v1/videos/{id}/content.
pub async fn content(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if state.engine.is_none() {
        return not_found();
    }
    match state.video_jobs.content(&id, owner_of(&state, &headers)) {
        Content::Ok { artifact, mime } => {
            let bytes = artifact.bytes().to_vec();
            state.video_jobs.unpin(&artifact);
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", mime)
                .header("cache-control", "no-store")
                .body(axum::body::Body::from(bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Content::NotFound => not_found(),
        Content::NotReady(status) => problem(
            409,
            "invalid_request_error",
            "video_not_ready",
            &format!("the video job is not completed (status {})", status.name()),
        ),
    }
}

/// POST /v1/videos/{id}/cancel (videos_generations.zig:136 `cancel`).
pub async fn cancel(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if state.engine.is_none() {
        return not_found();
    }
    match state.video_jobs.cancel(&id, owner_of(&state, &headers)) {
        Some(job) => (StatusCode::OK, crate::json_write::PythonJson(job)).into_response(),
        None => not_found(),
    }
}

/// DELETE /v1/videos/{id} (videos_generations.zig:145 `delete`).
pub async fn delete(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if state.engine.is_none() {
        return not_found();
    }
    match state.video_jobs.remove(&id, owner_of(&state, &headers)) {
        Deleted::Deleted => StatusCode::NO_CONTENT.into_response(),
        Deleted::NotFound => not_found(),
    }
}

/// Malformed video shapes and method mismatches never fall through to the
/// generic unknown-path refusal (videos_generations.zig:55 `reject`).
pub fn fallback(method: &str, raw_path: &str) -> Option<Response> {
    if !route::looks_like(raw_path) {
        return None;
    }
    if let Some(node) = route::node(raw_path) {
        let handled = matches!(
            (method, node.kind),
            ("DELETE", route::Kind::Status)
                | ("GET", route::Kind::Status | route::Kind::Content)
                | ("POST", route::Kind::Cancel)
        );
        if handled {
            return None;
        }
        if method == "GET" && node.kind == route::Kind::Cancel {
            return Some(problem(
                405,
                "invalid_request_error",
                "video_method",
                "cancel is a POST route",
            ));
        }
        if method == "DELETE" {
            return Some(problem(
                405,
                "invalid_request_error",
                "video_method",
                "only the job itself can be deleted",
            ));
        }
    }
    Some(not_found())
}

fn not_found() -> Response {
    problem(
        404,
        "invalid_request_error",
        "video_not_found",
        "video job not found",
    )
}

fn problem(status: u16, kind: &str, code: &str, message: &str) -> Response {
    let body = json!({"error": {"message": message, "type": kind, "code": code}});
    (
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        crate::json_write::PythonJson(body),
    )
        .into_response()
}

fn problem_with_retry(status: u16, kind: &str, code: &str, message: &str) -> Response {
    let body = json!({"error": {"message": message, "type": kind, "code": code}});
    (
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        [("Retry-After", "1")],
        crate::json_write::PythonJson(body),
    )
        .into_response()
}

fn refused_response(refused: &Refused) -> Response {
    let status = StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
    let body = crate::json_write::PythonJson(errors::wrap_error(errors::error_body(
        refused, "input",
    )));
    if refused.kind == Kind::Capacity {
        return (status, [("Retry-After", "30")], body).into_response();
    }
    (status, body).into_response()
}

/// A host-test HTTP reply split at its head/body boundary (the pure half of
/// `videos_generations_harness.zig:169 Reply`).
///
/// Upstream: `Reply` (videos_generations_harness.zig:169).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reply<'a> {
    pub head: &'a str,
    pub body: &'a str,
}

impl<'a> Reply<'a> {
    /// The status code from the reply line.
    ///
    /// Upstream: `Reply.code` (videos_generations_harness.zig:173).
    #[must_use]
    pub fn code(&self) -> u16 {
        let Some(space) = self.head.find(' ') else {
            return 0;
        };
        let rest = &self.head[space + 1..];
        if rest.len() < 3 {
            return 0;
        }
        rest[..3].parse().unwrap_or(0)
    }

    /// One header value, case-insensitively, trimmed of spaces.
    ///
    /// Upstream: `Reply.header` (videos_generations_harness.zig:177).
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&'a str> {
        let mut lines = self.head.split("\r\n");
        let _ = lines.next();
        for line in lines {
            let Some(colon) = line.find(':') else {
                continue;
            };
            if line[..colon].eq_ignore_ascii_case(name) {
                return Some(line[colon + 1..].trim_matches(' '));
            }
        }
        None
    }

    /// The body parsed as JSON; None on a parse error.
    ///
    /// Upstream: `Reply.value` (videos_generations_harness.zig:186).
    #[must_use]
    pub fn value(&self) -> Option<Value> {
        crate::json_parse::parse(self.body.as_bytes()).ok()
    }
}

/// A `/v1/videos/{id}{tail}` request line.
///
/// Upstream: `routeLine` (videos_generations_harness.zig:241).
#[must_use]
pub fn route_line(method: &str, id: &str, tail: &str) -> String {
    format!("{method} /v1/videos/{id}{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tensorfold_engine::engine::{Info, Memory};
    use tensorfold_engine::event::{Event, Finished, Stats as EvStats};
    use tensorfold_engine::EventSink;
    use tensorfold_engine::video::{VideoInfo, VideoProgress, VideoRequest, VideoResult, VideoSubmitError};
    use tensorfold_engine::Reason;

    struct FakeVideo {
        stop: AtomicBool,
        clip_len: usize,
    }

    impl FakeVideo {
        fn engine(clip_len: usize) -> Arc<dyn Engine> {
            Arc::new(FakeVideo {
                stop: AtomicBool::new(false),
                clip_len,
            })
        }
    }

    impl Engine for FakeVideo {
        fn info(&self) -> Info {
            Info {
                text_generation: false,
                video: Some(VideoInfo {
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
                }),
                ..Info::default()
            }
        }
        fn serves_video(&self) -> bool {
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
        fn cancel(&self, _id: tensorfold_engine::Id) {
            self.stop.store(true, Ordering::Release);
        }
        fn status(&self, _stream_tokens: &mut [u32]) -> tensorfold_engine::Status {
            tensorfold_engine::Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            None
        }
        fn submit_video_hook(
            &self,
            id: tensorfold_engine::Id,
            request: &mut VideoRequest<'_>,
            sink: &mut dyn EventSink,
        ) -> Result<(), VideoSubmitError> {
            for frame in 1..=request.frames {
                if let Some(observer) = request.observer.as_mut() {
                    if !observer.publish(VideoProgress {
                        frames: frame,
                        total: request.frames,
                    }) {
                        break;
                    }
                }
            }
            let mut clip = vec![0u8; self.clip_len];
            if clip.len() >= 9 {
                clip[..9].copy_from_slice(b"YUV4MPEG2");
            }
            request.clip.extend_from_slice(&clip);
            request.result = VideoResult {
                bytes: clip.len(),
                frames: request.frames,
                reason: Reason::Stop,
            };
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: Reason::Stop,
                    message: String::new(),
                    stats: EvStats::default(),
                    failure_code: None,
                }),
            );
            Ok(())
        }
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

    fn state_with(engine: Arc<dyn Engine>) -> Arc<AppState> {
        let tokenizer = byte_tokenizer();
        let dir = std::env::temp_dir().join(format!(
            "tf-videos-route-{}-{}",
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
        Arc::new(AppState::new(crate::Config::new("m".into())).with_engine(engine, text))
    }

    use tower::util::ServiceExt;

    async fn call(
        state: Arc<AppState>,
        method: &str,
        uri: &str,
        body: &str,
        key: Option<&str>,
    ) -> (StatusCode, HeaderMap, axum::body::Bytes) {
        let app = crate::routes::router(state);
        let mut builder = HttpRequest::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json");
        if let Some(key) = key {
            builder = builder.header("authorization", format!("Bearer {key}"));
        }
        let response = app
            .oneshot(builder.body(Body::from(body.to_string())).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let headers = response.headers().clone();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, headers, bytes)
    }

    async fn wait_done(state: &Arc<AppState>, id: &str) {
        for _ in 0..200 {
            let json: Value = state.video_jobs.poll(id, None).unwrap();
            if json["status"] == "completed" || json["status"] == "failed" {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        panic!("video job did not finish");
    }

    /// Port-added: a posted video job runs, its content is served with its
    /// container type, and delete removes it (mirrors
    /// `videos_generations_test.zig`'s lifecycle walk).
    #[tokio::test]
    async fn post_runs_returns_content_and_deletes() {
        let state = state_with(FakeVideo::engine(32));
        let (status, headers, bytes) = call(
            state.clone(),
            "POST",
            "/v1/videos",
            r#"{"model":"m","prompt":"waves","width":64,"height":64,"frames":4}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(headers["retry-after"], "1");
        let job: Value = serde_json::from_slice(&bytes).unwrap();
        let id = job["id"].as_str().unwrap().to_string();
        assert_eq!(job["status"], "queued");
        assert_eq!(headers["location"], format!("/v1/videos/{id}"));
        wait_done(&state, &id).await;
        let (status, headers, content) =
            call(state.clone(), "GET", &format!("/v1/videos/{id}/content"), "", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers["content-type"], "video/x-yuv4mpeg");
        assert_eq!(&content[..9], b"YUV4MPEG2");
        let (status, _, _) = call(
            state.clone(),
            "DELETE",
            &format!("/v1/videos/{id}"),
            "",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        let (status, _, _) =
            call(state.clone(), "GET", &format!("/v1/videos/{id}"), "", None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(state.video_jobs.stats().bytes, 0);
    }

    /// Port-added: malformed video paths are 404 video_not_found, wrong
    /// methods 405 video_method, and a non-video engine refuses 501.
    #[tokio::test]
    async fn malformed_paths_and_methods_keep_the_video_error_codes() {
        let state = state_with(FakeVideo::engine(8));
        for (method, path, want) in [
            ("GET", "/v1/videos/x/models", 404),
            ("GET", "/v1/videos/a/b/c", 404),
            ("GET", "/v1/videos/video_zz", 404),
            ("DELETE", "/v1/videos/video_0123456789abcdef0123456789abcdef/content", 405),
            ("GET", "/v1/videos/video_0123456789abcdef0123456789abcdef/cancel", 405),
        ] {
            let (status, _, bytes) = call(state.clone(), method, path, "", None).await;
            assert_eq!(status.as_u16(), want, "{method} {path}");
            let json: Value = serde_json::from_slice(&bytes).unwrap();
            let code = if want == 404 {
                "video_not_found"
            } else {
                "video_method"
            };
            assert_eq!(json["error"]["code"], code, "{method} {path}");
        }
        let bare = Arc::new(AppState::new(crate::Config::new("m".into())));
        let (status, _, bytes) = call(
            bare,
            "POST",
            "/v1/videos",
            r#"{"model":"m","prompt":"x"}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        let json: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["error"]["code"], "video_not_supported");
    }

    /// Port-added: the video harness's pure `Reply` parsing and `routeLine`
    /// helper (videos_generations_harness.zig:169-189,241).
    #[test]
    fn video_harness_reply_parses_status_headers_body_and_route_lines() {
        let reply = Reply {
            head: "HTTP/1.1 202 Accepted\r\nLocation: /v1/videos/video_0123456789abcdef0123456789abcdef\r\nRetry-After: 1",
            body: "{\"id\": \"video_0123456789abcdef0123456789abcdef\", \"status\": \"queued\"}",
        };
        assert_eq!(reply.code(), 202);
        assert_eq!(
            reply.header("location"),
            Some("/v1/videos/video_0123456789abcdef0123456789abcdef")
        );
        assert_eq!(reply.header("retry-after"), Some("1"));
        assert_eq!(reply.header("missing"), None);
        let value = reply.value().unwrap();
        assert_eq!(value["status"], "queued");
        assert_eq!(Reply { head: "garbled", body: "not json" }.code(), 0);
        assert!(Reply { head: "HTTP/1.1 404 Not Found\r\n", body: "not json" }.value().is_none());
        assert_eq!(
            route_line("GET", "video_0123456789abcdef0123456789abcdef", "/content"),
            "GET /v1/videos/video_0123456789abcdef0123456789abcdef/content"
        );
        assert_eq!(route_line("POST", "video_0123456789abcdef0123456789abcdef", "/cancel"), "POST /v1/videos/video_0123456789abcdef0123456789abcdef/cancel");
    }

    /// Upstream: `videos_route.zig:1` route shapes: the id and kind behind
    /// each exact video path, query stripped, trailing slash rejected.
    #[test]
    fn video_route_node_and_raw_path_shapes() {
        let id = "video_0123456789abcdef0123456789abcdef";
        assert!(route::creates("/v1/videos?x=1"));
        assert!(!route::creates("/v1/videos/"));
        assert_eq!(route::raw_path("/v1/videos/x?y=1"), "/v1/videos/x");
        assert_eq!(
            route::node(&format!("/v1/videos/{id}?q=1")),
            Some(route::Node { id, kind: route::Kind::Status })
        );
        assert_eq!(
            route::node(&format!("/v1/videos/{id}/content")).map(|n| n.kind),
            Some(route::Kind::Content)
        );
        assert_eq!(
            route::node(&format!("/v1/videos/{id}/cancel")).map(|n| n.kind),
            Some(route::Kind::Cancel)
        );
        assert_eq!(route::node("/v1/videos/"), None);
        assert_eq!(route::node(&format!("/v1/videos/{id}/")), None);
        assert_eq!(route::node(&format!("/v1/videos/{id}/other")), None);
        assert_eq!(route::node("/v1/videos/../cancel"), None);
    }

    /// Port-added: strict validation refusals return 400 before the store,
    /// and a keyed server scopes job reads to their owner's digest.
    #[tokio::test]
    async fn validation_refusals_and_key_ownership() {
        let state = state_with(FakeVideo::engine(8));
        let (status, _, bytes) = call(
            state,
            "POST",
            "/v1/videos",
            r#"{"model":"m","prompt":"x","top_p":1}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let json: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            json["error"]["message"],
            "unknown videos request field: top_p"
        );
        let auth = crate::auth::Auth::init(
            &["key-a".into(), "key-b".into()],
            "",
            None,
            false,
        )
        .unwrap();
        let dir = std::env::temp_dir().join(format!(
            "tf-videos-route-key-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        )
        .unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let state = Arc::new(
            AppState::new(crate::Config::new("m".into()))
                .with_auth(auth)
                .with_engine(
                    FakeVideo::engine(8),
                    Arc::new(crate::Text::read(byte_tokenizer(), template, vec![301])),
                ),
        );
        let (status, _, bytes) = call(
            state.clone(),
            "POST",
            "/v1/videos",
            r#"{"model":"m","prompt":"waves","width":64,"height":64,"frames":4}"#,
            Some("key-a"),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let id = serde_json::from_slice::<Value>(&bytes).unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let (status, _, _) = call(
            state.clone(),
            "GET",
            &format!("/v1/videos/{id}"),
            "",
            Some("key-b"),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _, _) = call(
            state,
            "GET",
            &format!("/v1/videos/{id}"),
            "",
            Some("key-a"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }
    /// Upstream: `videos_generations_test.zig:285  test "videos_generations_test.
    /// confidential refuses before store entry, admission, idle wake or engine
    /// call"`.
    #[tokio::test]
    async fn confidential_refuses_before_store_entry() {
        let mut config = crate::Config::new("m".into());
        config.confidential = true;
        let tokenizer = byte_tokenizer();
        let dir = std::env::temp_dir().join(format!(
            "tf-videos-conf-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        )
        .unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let state = Arc::new(
            AppState::new(config).with_engine(
                FakeVideo::engine(8),
                Arc::new(crate::Text::read(tokenizer, template, vec![301])),
            ),
        );
        let (status, _, bytes) = call(
            state.clone(),
            "POST",
            "/v1/videos",
            r#"{"model":"m","prompt":"x"}"#,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let json: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["error"]["code"], "confidential");
        let stats = state.video_jobs.stats();
        assert_eq!(stats.active, 0);
        assert_eq!(stats.retained, 0);
        assert!(state.video_jobs.poll("video_0123456789abcdef0123456789abcdef", None).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `videos_auth_test.zig:96  test "videos_auth_test. inference
    /// keys own their jobs; read, foreign inference and admin cannot read
    /// them"`.
    #[tokio::test]
    async fn inference_keys_own_their_jobs_and_read_keys_are_refused() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!(
            "tf-videos-auth-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let key_path = dir.join("keys");
        std::fs::write(
            &key_path,
            "app[inference]: infer-a\nsecond[inference]: infer-b\nmonitor[read]: read-c\nops[admin]: admin-d\n",
        )
        .unwrap();
        std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let auth = crate::auth::Auth::init(&[], "", Some(&key_path), false).unwrap();
        let tokenizer = byte_tokenizer();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        )
        .unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let state = Arc::new(
            AppState::new(crate::Config::new("m".into()))
                .with_auth(auth)
                .with_engine(
                    FakeVideo::engine(8),
                    Arc::new(crate::Text::read(tokenizer, template, vec![301])),
                ),
        );
        let (status, _, bytes) = call(
            state.clone(),
            "POST",
            "/v1/videos",
            r#"{"model":"m","prompt":"waves","width":64,"height":64,"frames":4}"#,
            Some("infer-a"),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let id = serde_json::from_slice::<Value>(&bytes).unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let path = format!("/v1/videos/{id}");
        assert_eq!(
            call(state.clone(), "GET", &path, "", Some("infer-a")).await.0,
            StatusCode::OK
        );
        assert_eq!(
            call(state.clone(), "GET", &path, "", Some("infer-b")).await.0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call(state.clone(), "GET", &path, "", Some("read-c")).await.0,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            call(state.clone(), "GET", &path, "", Some("admin-d")).await.0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call(state.clone(), "POST", &format!("{path}/cancel"), "", Some("infer-b")).await.0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call(state.clone(), "DELETE", &path, "", Some("read-c")).await.0,
            StatusCode::FORBIDDEN
        );
        let (status, _, bytes) = call(
            state.clone(),
            "POST",
            "/v1/videos",
            r#"{"model":"m","prompt":"waves","width":64,"height":64,"frames":4}"#,
            Some("read-c"),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert!(String::from_utf8_lossy(&bytes).contains("insufficient_scope"));
        assert_eq!(
            call(
                state.clone(),
                "POST",
                "/v1/videos",
                r#"{"model":"m","prompt":"waves","width":64,"height":64,"frames":4}"#,
                Some("admin-d"),
            )
            .await
            .0,
            StatusCode::ACCEPTED
        );
        assert_eq!(
            call(state.clone(), "GET", "/v1/videos/x/models", "", Some("admin-d")).await.0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call(state.clone(), "GET", "/v1/videos/x/models", "", Some("infer-a")).await.0,
            StatusCode::FORBIDDEN
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

}
