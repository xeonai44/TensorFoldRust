//! POST /v1/ocr and POST /ocr: the body read once, the /ocr dialect chosen
//! (docs/api.md OCR), then its handler.
//!
//! Port of `zig/src/server/ocr/route.zig` (122 lines): the dialect selection
//! (`select`, `mixed`, `mixed_parts`) and the HTTP `post` handler over the
//! axum router, dispatching each dialect to its ported decoder, page loop
//! and encoder.

use super::budget;
use super::doctr;
use super::liteparse;
use super::mistral;
use super::mistral_reply;
use super::paddlex;
use super::paddlex_reply;
use super::run;
use super::types::{Class, Fault, StepError};
use crate::multipart;
use crate::query;
use axum::body::Body;
use axum::extract::{OriginalUri, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use serde_json::{json, Value};
use std::sync::Arc;

/// The client contracts POST /ocr answers in.
///
/// Upstream: `route.zig:17  pub const Dialect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Paddlex,
    Doctr,
    Liteparse,
}

/// A chosen dialect, with the multipart parts when choosing it parsed them.
///
/// Upstream: `route.zig:20  pub const Selected`.
pub struct Selected<'a> {
    pub dialect: Dialect,
    pub parts: Option<Vec<multipart::Part<'a>>>,
}

/// A request no dialect takes: its status and message, sent in the OpenAI
/// error shape.
///
/// Upstream: `route.zig:23  pub const Refusal`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub status: u16,
    pub message: String,
}

/// Upstream: `route.zig:26  pub const Selection`.
pub enum Selection<'a> {
    Ok(Selected<'a>),
    Refused(Refusal),
}

fn refuse<'a>(status: u16, message: impl Into<String>) -> Selection<'a> {
    Selection::Refused(Refusal {
        status,
        message: message.into(),
    })
}

/// The /ocr dialect: `?format=` first, then the media type, then the
/// multipart part names (docs/api.md OCR).
///
/// Upstream: `route.zig:56  pub fn select`.
pub fn select<'a>(
    raw_path: &str,
    content_type: Option<&str>,
    body: &'a [u8],
) -> Selection<'a> {
    let format = match query::get(raw_path, "format") {
        Ok(v) => v,
        Err(query::Error::Malformed) => {
            return refuse(400, "the format query parameter is malformed");
        }
        Err(query::Error::Repeated) => {
            return refuse(400, "the format query parameter is repeated; send it once");
        }
    };
    if let Some(f) = format {
        let dialect = match f.as_ref() {
            b"paddlex" => Dialect::Paddlex,
            b"doctr" => Dialect::Doctr,
            b"liteparse" => Dialect::Liteparse,
            _ => return refuse(400, "format must be paddlex, doctr or liteparse"),
        };
        return Selection::Ok(Selected {
            dialect,
            parts: None,
        });
    }
    let ct = trim(content_type.unwrap_or("").as_bytes(), b" \t");
    if ct.is_empty() {
        let first = trim_start(body, b" \t\r\n");
        if first.first() == Some(&b'{') {
            return Selection::Ok(Selected {
                dialect: Dialect::Paddlex,
                parts: None,
            });
        }
        return refuse(
            415,
            "the request has no Content-Type; send JSON (PaddleX) or multipart/form-data (docTR, LiteParse)",
        );
    }
    let semi = ct.iter().position(|&b| b == b';').unwrap_or(ct.len());
    let media = trim(&ct[..semi], b" \t");
    let media_is = |name: &str| media.eq_ignore_ascii_case(name.as_bytes());
    if media_is("application/json")
        || (starts_ignore_case(media, b"application/") && ends_ignore_case(media, b"+json"))
    {
        return Selection::Ok(Selected {
            dialect: Dialect::Paddlex,
            parts: None,
        });
    }
    if !media_is("multipart/form-data") {
        return refuse(
            415,
            format!(
                "unsupported Content-Type {}; send JSON (PaddleX) or multipart/form-data (docTR, LiteParse)",
                String::from_utf8_lossy(media)
            ),
        );
    }
    let Some(bound) = multipart::boundary(ct) else {
        return refuse(400, "multipart/form-data needs a boundary parameter");
    };
    let parts = match multipart::parse(body, bound) {
        Ok(p) => p,
        Err(_) => return refuse(400, "the multipart body is malformed"),
    };
    if mixed(&parts) {
        return refuse(400, MIXED_PARTS);
    }
    let mut files = 0usize;
    let mut file = 0usize;
    for p in &parts {
        files += usize::from(p.name.as_ref() == b"files");
        file += usize::from(p.name.as_ref() == b"file");
    }
    if files > 0 {
        return Selection::Ok(Selected {
            dialect: Dialect::Doctr,
            parts: Some(parts),
        });
    }
    if file == 1 {
        return Selection::Ok(Selected {
            dialect: Dialect::Liteparse,
            parts: Some(parts),
        });
    }
    refuse(
        400,
        "a multipart OCR request needs one or more files parts (docTR) or exactly one file part (LiteParse)",
    )
}

/// The refusal for parts of both dialects: docTR would drop the `file` part
/// and LiteParse the `files` parts.
///
/// Upstream: `route.zig:108  pub const mixed_parts`.
pub const MIXED_PARTS: &str = "a multipart OCR request has both files parts (docTR) and a file part (LiteParse); send one kind";

/// Whether `parts` hold both `files` and `file` parts; refused on every
/// path, `?format=` included.
///
/// Upstream: `route.zig:112  pub fn mixed`.
pub fn mixed(parts: &[multipart::Part<'_>]) -> bool {
    let mut files = false;
    let mut file = false;
    for p in parts {
        files = files || p.name.as_ref() == b"files";
        file = file || p.name.as_ref() == b"file";
    }
    files && file
}

fn trim<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut a = 0;
    while a < s.len() && set.contains(&s[a]) {
        a += 1;
    }
    let mut b = s.len();
    while b > a && set.contains(&s[b - 1]) {
        b -= 1;
    }
    &s[a..b]
}

fn trim_start<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut a = 0;
    while a < s.len() && set.contains(&s[a]) {
        a += 1;
    }
    &s[a..]
}

fn starts_ignore_case(s: &[u8], prefix: &[u8]) -> bool {
    s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix)
}

fn ends_ignore_case(s: &[u8], suffix: &[u8]) -> bool {
    s.len() >= suffix.len() && s[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

/// The OpenAI error shape for refusals made before a dialect is known
/// (upstream `route.zig:116 sendOpenAi`).
pub fn send_openai(status: u16, kind: crate::errors::Kind, message: &str) -> Response {
    let refused = crate::errors::Refused {
        kind,
        message: message.to_string(),
        code: None,
        handover_status: None,
    };
    let body = crate::errors::wrap_error(crate::errors::error_body(&refused, "body"));
    json_response(status, &serde_json::to_string(&body).unwrap_or_else(|_| {
        "{\"error\": {\"message\": \"out of memory\"}}".into()
    }))
}

fn json_response(status: u16, body: &str) -> Response {
    let code = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    Response::builder()
        .status(code)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

use axum::response::IntoResponse;

fn fault_response(
    dialect: Dialect,
    fault: &Fault,
    log_id: Option<&str>,
) -> Response {
    let (status, body) = match dialect {
        Dialect::Paddlex => (
            paddlex_reply::status(fault.class),
            paddlex_reply::error_body(log_id.unwrap_or(""), fault),
        ),
        Dialect::Doctr => (
            doctr::status(fault.class),
            doctr::error_body(&fault.message),
        ),
        Dialect::Liteparse => (
            liteparse::status(fault.class),
            liteparse::error_body(&fault.message),
        ),
    };
    let retry = (fault.class == Class::Capacity).then(|| fault.retry_after.unwrap_or(1));
    response_with_retry(status, &body, retry)
}

fn response_with_retry(status: u16, body: &str, retry: Option<u32>) -> Response {
    let code = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut builder = Response::builder()
        .status(code)
        .header("content-type", "application/json");
    if let Some(secs) = retry {
        builder = builder.header("retry-after", secs.to_string());
    }
    builder
        .body(Body::from(body.to_string()))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

fn mistral_fault(fault: &Fault) -> Response {
    let status = mistral_reply::status(fault.class);
    let retry = (fault.class == Class::Capacity).then(|| fault.retry_after.unwrap_or(1));
    response_with_retry(status, &mistral_reply::error_body(fault), retry)
}

fn fresh_log_id() -> String {
    let id = crate::ids::uuid4();
    String::from_utf8_lossy(&id).into_owned()
}

fn cancelled() -> Response {
    Response::builder()
        .status(StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_REQUEST))
        .header("connection", "close")
        .body(Body::empty())
        .unwrap_or_else(|_| StatusCode::BAD_REQUEST.into_response())
}

/// POST /ocr and POST /v1/ocr: the body read once, the /ocr dialect chosen,
/// then its handler. Upstream `route.zig:33 post`.
pub async fn post(
    State(state): State<Arc<crate::state::AppState>>,
    OriginalUri(uri): OriginalUri,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let route_path = uri.path().trim_end_matches('/');
    let is_mistral = route_path == "/v1/ocr";
    let raw_path = uri
        .path_and_query()
        .map(|p| p.as_str().to_string())
        .unwrap_or_else(|| uri.path().to_string());
    let bytes = match axum::body::to_bytes(body, crate::ocr::HTTP_BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => {
            let message = "request body exceeds the 32 MiB limit";
            if is_mistral {
                let fault = Fault {
                    class: Class::BadInput,
                    message: message.into(),
                    ..Fault::default()
                };
                return mistral_fault(&fault);
            }
            return send_openai(400, crate::errors::Kind::Request, message);
        }
    };
    if is_mistral {
        let key_digest = state.auth.key_digest(&headers);
        return tokio::task::block_in_place(|| mistral_post(&state, &bytes, key_digest));
    }
    let ct = headers.get("content-type").and_then(|v| v.to_str().ok());
    let selected = select(&raw_path, ct, &bytes);
    match selected {
        Selection::Refused(r) => {
            // a model that cannot read pages says so first, whatever the body
            if let Some(m) = run::gate_refusal_state(&state) {
                return send_openai(400, crate::errors::Kind::Request, m);
            }
            send_openai(r.status, crate::errors::Kind::Request, &r.message)
        }
        Selection::Ok(s) => {
            let selected_parts = s.parts;
            let dialect = s.dialect;
            tokio::task::block_in_place(|| match dialect {
                Dialect::Paddlex => paddlex_post(&state, &raw_path, &bytes),
                Dialect::Doctr => {
                    doctr_post(&state, &raw_path, ct, selected_parts.as_deref(), &bytes)
                }
                Dialect::Liteparse => {
                    liteparse_post(&state, ct, selected_parts.as_deref(), &bytes)
                }
            })
        }
    }
}

fn paddlex_post(state: &Arc<crate::state::AppState>, path: &str, body: &[u8]) -> Response {
    let mut fault = Fault::internal();
    let mut log_id = String::new();
    match paddlex_handle(state, path, body, &mut fault, &mut log_id) {
        Ok(out) => json_response(200, &out),
        Err(StepError::Cancelled) => cancelled(),
        Err(StepError::Faulted(_)) => {
            if log_id.is_empty() {
                log_id = fresh_log_id();
            }
            fault_response(Dialect::Paddlex, &fault, Some(&log_id))
        }
    }
}

fn paddlex_handle(
    state: &Arc<crate::state::AppState>,
    _path: &str,
    body: &[u8],
    fault: &mut Fault,
    log_id: &mut String,
) -> Result<String, StepError> {
    let raw: Value = match crate::json_parse::parse(body) {
        Ok(v) => v,
        Err(m) => {
            let issues = json!([{
                "type": "json_invalid",
                "loc": "body",
                "msg": format!("the body is not valid JSON: {m}"),
            }]);
            fault.fail(Class::BadInput, serde_json::to_string(&issues).unwrap_or_default())?;
            unreachable!()
        }
    };
    if let Some(v) = raw.get("logId").and_then(Value::as_str) {
        if !v.is_empty() {
            *log_id = v.to_string();
        }
    }
    run::gate_state(state, fault)?;
    let fetch_closure = |url: &str, _max: usize, _deadline: i128, _media: &[&str]| state.fetch_url(url);
    let fetch_obj = crate::images::Fetch { get: &fetch_closure };
    let fetch: Option<crate::images::Fetch<'_>> = if state.config.vision_urls {
        Some(fetch_obj)
    } else {
        None
    };
    let facts = paddlex::Facts::of(state.config.vision_pdf, state.config.vision_urls);
    let req = paddlex::decode_with(raw, facts, fetch, fault)?;
    let geometry = state
        .engine_info
        .as_ref()
        .and_then(|i| i.ocr.as_ref())
        .map(|o| o.geometry())
        .unwrap_or(tensorfold_engine::ocr::Geometry::None);
    let mut enc = paddlex_reply::Encoder::new(req.options, geometry);
    let mut generator = run::ChatGenerator { state };
    let gone = || false;
    let is_pdf = req.source.kind == super::types::SourceKind::Pdf;
    run::run(
        state,
        std::slice::from_ref(&req.source),
        &mut enc,
        &mut generator,
        fault,
        &gone,
    )?;
    if log_id.is_empty() {
        *log_id = fresh_log_id();
    }
    Ok(enc.reply(log_id, is_pdf))
}

fn doctr_post(
    state: &Arc<crate::state::AppState>,
    path: &str,
    content_type: Option<&str>,
    parts_in: Option<&[multipart::Part<'_>]>,
    body: &[u8],
) -> Response {
    let mut fault = Fault::internal();
    match doctr_handle(state, path, content_type, parts_in, body, &mut fault) {
        Ok(out) => json_response(200, &out),
        Err(StepError::Cancelled) => cancelled(),
        Err(StepError::Faulted(_)) => fault_response(Dialect::Doctr, &fault, None),
    }
}

fn doctr_handle(
    state: &Arc<crate::state::AppState>,
    path: &str,
    content_type: Option<&str>,
    parts_in: Option<&[multipart::Part<'_>]>,
    body: &[u8],
    fault: &mut Fault,
) -> Result<String, StepError> {
    run::gate_state(state, fault)?;
    let o = doctr::options(path, fault)?;
    let parsed_parts;
    let parts: &[multipart::Part<'_>] = match parts_in {
        Some(p) => p,
        None => {
            parsed_parts = doctr::parts_of(content_type, body, fault)?;
            &parsed_parts
        }
    };
    let sources = doctr::files(parts, state.config.vision_pdf, fault)?;
    let geometry = state
        .engine_info
        .as_ref()
        .and_then(|i| i.ocr.as_ref())
        .map(|o| o.geometry())
        .unwrap_or(tensorfold_engine::ocr::Geometry::None);
    let mut enc = doctr::Encoder::new(o, geometry, sources.clone());
    let mut generator = run::ChatGenerator { state };
    let gone = || false;
    run::run(state, &sources, &mut enc, &mut generator, fault, &gone)?;
    let value = Value::Array(enc.pages.clone());
    Ok(serde_json::to_string(&value).unwrap_or_default())
}

fn liteparse_post(
    state: &Arc<crate::state::AppState>,
    content_type: Option<&str>,
    parts_in: Option<&[multipart::Part<'_>]>,
    body: &[u8],
) -> Response {
    let mut fault = Fault::internal();
    match liteparse_handle(state, content_type, parts_in, body, &mut fault) {
        Ok(out) => json_response(200, &out),
        Err(StepError::Cancelled) => cancelled(),
        Err(StepError::Faulted(_)) => fault_response(Dialect::Liteparse, &fault, None),
    }
}

fn liteparse_handle(
    state: &Arc<crate::state::AppState>,
    content_type: Option<&str>,
    parts_in: Option<&[multipart::Part<'_>]>,
    body: &[u8],
    fault: &mut Fault,
) -> Result<String, StepError> {
    run::gate_state(state, fault)?;
    let geometry = state
        .engine_info
        .as_ref()
        .and_then(|i| i.ocr.as_ref())
        .map(|o| o.geometry())
        .unwrap_or(tensorfold_engine::ocr::Geometry::None);
    if geometry == tensorfold_engine::ocr::Geometry::None {
        fault.fail(Class::BadInput, liteparse::NO_BOXES)?;
    }
    let parsed_parts;
    let parts: &[multipart::Part<'_>] = match parts_in {
        Some(p) => p,
        None => {
            parsed_parts = liteparse::parse_parts(content_type, body, fault)?;
            &parsed_parts
        }
    };
    let source = liteparse::decode(parts, fault)?;
    let mut enc = liteparse::Encoder::new(geometry);
    let mut generator = run::ChatGenerator { state };
    let gone = || false;
    run::run(
        state,
        std::slice::from_ref(&source),
        &mut enc,
        &mut generator,
        fault,
        &gone,
    )?;
    Ok(enc.reply())
}

fn mistral_post(
    state: &Arc<crate::state::AppState>,
    body: &[u8],
    key_digest: Option<[u8; 32]>,
) -> Response {
    let mut fault = Fault::internal();
    match mistral_handle(state, body, &mut fault, key_digest) {
        Ok(out) => json_response(200, &out),
        Err(StepError::Cancelled) => cancelled(),
        Err(StepError::Faulted(_)) => mistral_fault(&fault),
    }
}

fn mistral_handle(
    state: &Arc<crate::state::AppState>,
    body: &[u8],
    fault: &mut Fault,
    key_digest: Option<[u8; 32]>,
) -> Result<String, StepError> {
    run::gate_state(state, fault)?;
    // The API key's prompt-cache salt (upstream mistral.zig:45:
    // `ofRequest(srv, 0, conn.key_digest)`).
    let salt = crate::cache_salt::of_request(
        &state.tool_ids,
        state.config.cache_salt_per_key,
        0,
        key_digest,
    );
    let raw: Value = match crate::json_parse::parse(body) {
        Ok(v) => v,
        Err(m) => {
            fault.class = Class::BadInput;
            fault.message = m;
            fault.loc = vec!["body".into()];
            return Err(StepError::Faulted(super::types::Faulted));
        }
    };
    let geometry = state
        .engine_info
        .as_ref()
        .and_then(|i| i.ocr.as_ref())
        .map(|o| o.geometry())
        .unwrap_or(tensorfold_engine::ocr::Geometry::None);
    let facts = mistral::Facts::of(
        geometry,
        state.config.vision_pdf,
        state.config.vision_urls,
        budget::Pages::init().left,
    );
    let fetch_closure = |url: &str, _max: usize, _deadline: i128, _media: &[&str]| state.fetch_url(url);
    let fetch_obj = crate::images::Fetch { get: &fetch_closure };
    let fetch: Option<crate::images::Fetch<'_>> = if state.config.vision_urls {
        Some(fetch_obj)
    } else {
        None
    };
    let req = mistral::decode_with(raw.clone(), facts, fetch, fault)?;
    let mut enc = mistral_reply::Encoder::new(req.options);
    let mut generator = run::ChatGenerator { state };
    let gone = || false;
    let result = run::run_salted(
        state,
        std::slice::from_ref(&req.source),
        &mut enc,
        &mut generator,
        fault,
        &gone,
        salt,
    );
    result?;
    Ok(enc.reply(&crate::chat::reply_model(state, &raw), req.doc_size))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORM: &str = "multipart/form-data; boundary=XyZ";

    fn parts(names: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        for n in names {
            out.extend_from_slice(
                format!(
                    "--XyZ\r\nContent-Disposition: form-data; name=\"{n}\"; filename=\"p.png\"\r\nContent-Type: image/png\r\n\r\nbytes\r\n"
                )
                .as_bytes(),
            );
        }
        out.extend_from_slice(b"--XyZ--\r\n");
        out
    }

    #[test]
    fn the_format_query_then_the_media_type_then_the_part_names_choose_the_dialect() {
        // upstream route_test.zig:17
        struct Case {
            path: &'static str,
            ct: Option<&'static str>,
            body: Vec<u8>,
            want: Option<Dialect>,
            status: u16,
        }
        let cases = vec![
            Case { path: "/ocr?format=liteparse", ct: Some("application/json"), body: vec![], want: Some(Dialect::Liteparse), status: 0 },
            Case { path: "/ocr?x=1&format=doctr", ct: None, body: vec![], want: Some(Dialect::Doctr), status: 0 },
            Case { path: "/ocr?format=tesseract", ct: Some("application/json"), body: vec![], want: None, status: 400 },
            Case { path: "/ocr?format=%zz", ct: Some("application/json"), body: vec![], want: None, status: 400 },
            Case { path: "/ocr?format=liteparse&format=liteparse", ct: Some(FORM), body: vec![], want: None, status: 400 },
            Case { path: "/ocr", ct: Some("application/json"), body: vec![], want: Some(Dialect::Paddlex), status: 0 },
            Case { path: "/ocr", ct: Some("Application/JSON; charset=utf-8"), body: vec![], want: Some(Dialect::Paddlex), status: 0 },
            Case { path: "/ocr", ct: Some("application/vnd.paddle+json"), body: vec![], want: Some(Dialect::Paddlex), status: 0 },
            Case { path: "/ocr", ct: None, body: b"  {\"file\": \"x\"}".to_vec(), want: Some(Dialect::Paddlex), status: 0 },
            Case { path: "/ocr", ct: None, body: b"file=x".to_vec(), want: None, status: 415 },
            Case { path: "/ocr", ct: Some("text/plain"), body: vec![], want: None, status: 415 },
            Case { path: "/ocr", ct: Some(FORM), body: parts(&["files", "files"]), want: Some(Dialect::Doctr), status: 0 },
            Case { path: "/ocr", ct: Some(FORM), body: parts(&["file", "files"]), want: None, status: 400 },
            Case { path: "/ocr", ct: Some(FORM), body: parts(&["file"]), want: Some(Dialect::Liteparse), status: 0 },
            Case { path: "/ocr", ct: Some(FORM), body: parts(&["file", "file"]), want: None, status: 400 },
            Case { path: "/ocr", ct: Some(FORM), body: parts(&["image"]), want: None, status: 400 },
            Case { path: "/ocr", ct: Some("multipart/form-data"), body: parts(&["file"]), want: None, status: 400 },
            Case { path: "/ocr", ct: Some(FORM), body: b"not multipart".to_vec(), want: None, status: 400 },
        ];
        for c in cases {
            match select(c.path, c.ct, &c.body) {
                Selection::Ok(s) => {
                    assert_eq!(Some(s.dialect), c.want);
                    if s.dialect != Dialect::Paddlex && c.status == 0 && !c.body.is_empty() {
                        assert!(s.parts.is_some());
                    }
                }
                Selection::Refused(r) => {
                    assert_eq!(None, c.want);
                    assert_eq!(r.status, c.status);
                }
            }
        }
    }

    #[test]
    fn files_and_file_parts_together_are_refused_on_every_path_the_format_query_included() {
        // upstream route_test.zig:57 (the dispatcher half is ported below as the
        // pure selection and envelope checks)
        let both = parts(&["files", "file"]);
        match select("/ocr", Some(FORM), &both) {
            Selection::Ok(_) => panic!("mixed parts accepted"),
            Selection::Refused(r) => {
                assert_eq!(r.status, 400);
                assert_eq!(r.message, MIXED_PARTS);
            }
        }
        // `?format=` chooses the dialect before parsing parts; the handler
        // parses them itself, so the mixed check belongs to the dialect
        // decoders below.
        for path in ["/ocr?format=doctr", "/ocr?format=liteparse"] {
            match select(path, Some(FORM), &both) {
                Selection::Ok(s) => {
                    assert!(s.parts.is_none(), "format query skips the parts parse");
                }
                Selection::Refused(_) => panic!("format query picks a dialect"),
            }
        }
        let mut fault = crate::ocr::types::Fault::default();
        let parts = multipart::parse(&both, b"XyZ").unwrap();
        assert!(matches!(crate::ocr::doctr::files(&parts, true, &mut fault), Err(crate::ocr::types::StepError::Faulted(_))));
        assert_eq!(fault.message, MIXED_PARTS);
        let mut fault = crate::ocr::types::Fault::default();
        assert!(matches!(crate::ocr::liteparse::decode(&parts, &mut fault), Err(crate::ocr::types::StepError::Faulted(_))));
        assert_eq!(fault.message, MIXED_PARTS);
    }

    #[test]
    fn ocr_answers_in_the_openai_shape_until_a_dialect_is_chosen() {
        // upstream route_test.zig:88 (pure refusals; the axum walk is skipped)
        let cases = [
            ("/ocr", Some("text/csv"), 415u16, "unsupported Content-Type text/csv"),
            ("/ocr/", Some(FORM), 400, "multipart body is malformed"),
        ];
        for (path, ct, status, says) in cases {
            match select(path, ct, b"{}") {
                Selection::Ok(_) => panic!("should refuse"),
                Selection::Refused(r) => {
                    assert_eq!(r.status, status);
                    assert!(r.message.contains(says), "{}", r.message);
                }
            }
        }
        match select("/ocr?format=liteparse&format=x", Some(FORM), b"{}") {
            Selection::Refused(r) => {
                assert_eq!(r.status, 400);
                assert_eq!(r.message, "the format query parameter is repeated; send it once");
            }
            Selection::Ok(_) => panic!("should refuse"),
        }
    }
}

#[cfg(test)]
mod route_http_tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use std::sync::Mutex;
    use tensorfold_engine::engine::{EventSink, Info, Status, SubmitError};
    use tensorfold_engine::event::{Event, Finished, Reason, Stats};
    use tensorfold_engine::vision::{PrepareError, PreparedImage, Size, Vision};
    use tensorfold_engine::ocr::{Geometry, Ocr, OcrBlock, ParseError};
    use tensorfold_engine::{Engine, Id, Request as EngineRequest};
    use tower::util::ServiceExt;

    struct FakeVision {
        frame: Option<Size>,
    }
    impl Vision for FakeVision {
        fn prepare(&self, _bytes: &[u8], _max_tokens: u32) -> Result<PreparedImage, PrepareError> {
            Ok(PreparedImage {
                pixels: Vec::new(),
                gh: 1,
                gw: 1,
                tokens: 1,
                hash: 7,
                frame: self.frame,
                ..Default::default()
            })
        }
        fn image_token(&self) -> u32 {
            256
        }
        fn image_tokens(&self) -> u32 {
            64
        }
        fn max_images(&self) -> u32 {
            4
        }
    }

    struct FakeOcr;
    impl Ocr for FakeOcr {
        fn prompt(&self) -> &str {
            "Read the page."
        }
        fn geometry(&self) -> Geometry {
            Geometry::Block
        }
        fn parse(&self, text: &[u8], original: Size, frame: Size) -> Result<Vec<OcrBlock>, ParseError> {
            crate::ocr::test_support::parse(text, original, frame)
                .map_err(|e| -> ParseError { e.into() })
        }
    }

    struct FakeEngine {
        replies: Mutex<std::collections::VecDeque<String>>,
        vision: bool,
        ocr: bool,
        /// Each submitted request's (cache_key, salted, cache_salt).
        seen: Mutex<Vec<(Vec<u32>, bool, u64)>>,
    }
    impl FakeEngine {
        fn make(reply: &str) -> std::sync::Arc<dyn Engine> {
            std::sync::Arc::new(FakeEngine {
                replies: Mutex::new(std::collections::VecDeque::from([reply.to_string()])),
                vision: true,
                ocr: true,
                seen: Mutex::new(Vec::new()),
            })
        }
    }
    impl Engine for FakeEngine {
        fn info(&self) -> Info {
            Info {
                context_window: 4096,
                cache_salt: true,
                ocr: self.ocr.then(|| std::sync::Arc::new(FakeOcr) as std::sync::Arc<dyn Ocr>),
                vision: self.vision.then(|| {
                    std::sync::Arc::new(FakeVision {
                        frame: Some(Size { width: 100, height: 50 }),
                    }) as std::sync::Arc<dyn Vision>
                }),
                ..Info::default()
            }
        }
        fn submit(
            &self,
            id: Id,
            request: Box<EngineRequest<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            self.seen.lock().unwrap().push((
                request.cache_key.to_vec(),
                request.salted,
                request.cache_salt,
            ));
            let reply = self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| "OK".into());
            let tokens: Vec<u32> = reply.bytes().map(u32::from).collect();
            sink.event(id, Event::Prefilled(0));
            if !tokens.is_empty() {
                sink.event(id, Event::Tokens(&tokens));
            }
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: Reason::Stop,
                    stats: Stats::default(),
                    message: String::new(),
                    failure_code: None,
                }),
            );
            Ok(())
        }
        fn cancel(&self, _id: Id) {}
        fn status(&self, _tokens: &mut [u32]) -> Status {
            Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
            None
        }
    }

    fn byte_tokenizer(image_token: bool) -> tensorfold_core::Tokenizer {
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
        let mut vocab = ahash::HashMap::<String, u32>::with_capacity_and_hasher(
            256,
            ahash::RandomState::default(),
        );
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
        if image_token {
            inner.add_special_tokens(&[tokenizers::AddedToken::from("<|image|>", true)]);
        }
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    fn fixture_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-ocr-fixture-{}-{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{% if m['role'] == 'user' %}{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for p in m['content'] %}{% if p['type'] == 'text' %}{{ p['text'] }}{% elif p['type'] == 'image_url' or p['type'] == 'image' %}<|image|>{% endif %}{% endfor %}{% endif %}{% endif %}{% endfor %}",
        )
        .unwrap();
        dir
    }

    fn harness(tag: &str, reply: &str) -> Arc<crate::state::AppState> {
        let engine = FakeEngine::make(reply);
        let tokenizer = byte_tokenizer(true);
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir(tag)).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let config = crate::Config::new("m".into());
        Arc::new(crate::state::AppState::new(config).with_engine(engine, text))
    }

    async fn send(
        state: Arc<crate::state::AppState>,
        path: &str,
        content_type: Option<&str>,
        body: Vec<u8>,
    ) -> (u16, Value) {
        let app = crate::routes::router(state);
        let mut builder = Request::builder().method("POST").uri(path);
        if let Some(ct) = content_type {
            builder = builder.header("content-type", ct);
        }
        let response = app
            .oneshot(builder.body(Body::from(body)).unwrap())
            .await
            .unwrap();
        let status = response.status().as_u16();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, value)
    }

    fn png_url() -> String {
        let png = crate::ocr::test_support::png(4, 3);
        crate::pdf::make_data_url("image/png", &png)
    }

    fn multipart_body(part_name: &str, filename: &str, mime: &str, bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(
            format!(
                "--XyZ\r\nContent-Disposition: form-data; name=\"{part_name}\"; filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n"
            )
            .as_bytes(),
        );
        out.extend_from_slice(bytes);
        out.extend_from_slice(b"\r\n--XyZ--\r\n");
        out
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn port_added_ocr_routes_answer_openaid_refusal_without_an_ocr_engine() {
        let state = Arc::new(crate::state::AppState::new(crate::Config::new("m".into())));
        let (status, body) = send(state, "/ocr", Some("text/csv"), b"{}".to_vec()).await;
        assert_eq!(status, 400);
        assert_eq!(body["error"]["message"], run::NO_READER);
        // with an OCR reader but no vision the gate names --vision
        let engine = Arc::new(FakeEngine {
            replies: Mutex::new(Default::default()),
            vision: false,
            ocr: true,
            seen: Mutex::new(Vec::new()),
        });
        let tokenizer = byte_tokenizer(false);
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir("gate")).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let state = Arc::new(
            crate::state::AppState::new(crate::Config::new("m".into()))
                .with_engine(engine, text),
        );
        let (status, body) = send(state, "/ocr", Some("text/csv"), b"{}".to_vec()).await;
        assert_eq!(status, 400);
        assert_eq!(body["error"]["message"], run::NO_VISION);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn port_added_paddlex_json_route_reads_a_page_through_the_chat_seam() {
        let state = harness("paddlex", "text 0 0 100 50\nHello");
        let body = serde_json::json!({"file": png_url(), "visualize": false, "logId": "log-1"});
        let (status, json) = send(
            state,
            "/ocr",
            Some("application/json"),
            serde_json::to_vec(&body).unwrap(),
        )
        .await;
        assert_eq!(status, 200, "{json}");
        assert_eq!(json["logId"], "log-1");
        assert_eq!(json["result"]["dataInfo"]["type"], "image");
        let pruned = &json["result"]["ocrResults"][0]["prunedResult"];
        assert_eq!(pruned["rec_texts"][0], "Hello");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn port_added_vision_urls_fetch_seam_feeds_a_url_document() {
        let png = crate::ocr::test_support::png(4, 3);
        let mut state = harness("urls", "text 0 0 100 50\nHello");
        let s = Arc::get_mut(&mut state).unwrap();
        s.config.vision_urls = true;
        let fetched = png.clone();
        s.fetcher = Some(Arc::new(move |url: &str| -> Result<Vec<u8>, String> {
            if url == "https://example.com/a.png" {
                Ok(fetched.clone())
            } else {
                Err("unexpected url".into())
            }
        }));
        let body = serde_json::json!({
            "file": "https://example.com/a.png",
            "visualize": false,
        });
        let (status, json) = send(
            state,
            "/ocr",
            Some("application/json"),
            serde_json::to_vec(&body).unwrap(),
        )
        .await;
        assert_eq!(status, 200, "{json}");
        assert_eq!(
            json["result"]["ocrResults"][0]["prunedResult"]["rec_texts"][0],
            "Hello"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn port_added_doctr_liteparse_and_mistral_routes_encode_their_shapes() {
        let png = crate::ocr::test_support::png(4, 3);
        let state = harness("doctr", "text 0 0 100 50\nHello");
        let body = multipart_body("files", "p.png", "image/png", &png);
        let (status, json) = send(
            state,
            "/ocr",
            Some("multipart/form-data; boundary=XyZ"),
            body,
        )
        .await;
        assert_eq!(status, 200, "{json}");
        assert_eq!(json[0]["name"], "p.png");
        assert_eq!(json[0]["items"][0]["blocks"][0]["lines"][0]["words"][0]["value"], "Hello");

        let state = harness("liteparse", "text 0 0 100 50\nHello");
        let body = multipart_body("file", "p.png", "image/png", &png);
        let (status, json) = send(
            state,
            "/ocr",
            Some("multipart/form-data; boundary=XyZ"),
            body,
        )
        .await;
        assert_eq!(status, 200, "{json}");
        assert_eq!(json["results"][0]["text"], "Hello");

        let state = harness("mistral", "text 0 0 100 50\nHello");
        let body = serde_json::json!({
            "model": "m",
            "document": {"type": "image_url", "image_url": png_url()},
        });
        let (status, json) = send(
            state,
            "/v1/ocr",
            Some("application/json"),
            serde_json::to_vec(&body).unwrap(),
        )
        .await;
        assert_eq!(status, 200, "{json}");
        assert_eq!(json["pages"][0]["markdown"], "Hello");
    }

    /// A page-Markdown reader (geometry none, as GLM-OCR): the whole reply,
    /// trimmed, as one page block.
    struct PageOcr {
        prompt: String,
        whole_page: bool,
    }
    impl Ocr for PageOcr {
        fn prompt(&self) -> &str {
            &self.prompt
        }
        fn geometry(&self) -> Geometry {
            if self.whole_page {
                Geometry::None
            } else {
                Geometry::Block
            }
        }
        fn parse(&self, text: &[u8], original: Size, frame: Size) -> Result<Vec<OcrBlock>, ParseError> {
            if self.whole_page {
                let page = String::from_utf8_lossy(text);
                let page = page.trim_matches(|c: char| c.is_ascii_whitespace());
                if page.is_empty() {
                    return Ok(Vec::new());
                }
                return Ok(vec![OcrBlock {
                    content: page.as_bytes().to_vec(),
                    quad: None,
                    kind: tensorfold_engine::ocr::Kind::Page,
                }]);
            }
            crate::ocr::test_support::parse(text, original, frame)
                .map_err(|e| -> ParseError { e.into() })
        }
    }

    struct PageEngine {
        replies: Mutex<std::collections::VecDeque<String>>,
        reader: PageOcr,
    }
    impl Engine for PageEngine {
        fn info(&self) -> Info {
            Info {
                context_window: 4096,
                ocr: Some(std::sync::Arc::new(PageOcr {
                    prompt: self.reader.prompt.clone(),
                    whole_page: self.reader.whole_page,
                }) as std::sync::Arc<dyn Ocr>),
                vision: Some(std::sync::Arc::new(FakeVision {
                    frame: Some(Size { width: 100, height: 50 }),
                }) as std::sync::Arc<dyn Vision>),
                ..Info::default()
            }
        }
        fn submit(
            &self,
            id: Id,
            _request: Box<EngineRequest<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            let reply = self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| "OK".into());
            let tokens: Vec<u32> = reply.bytes().map(u32::from).collect();
            sink.event(id, Event::Prefilled(0));
            if !tokens.is_empty() {
                sink.event(id, Event::Tokens(&tokens));
            }
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: Reason::Stop,
                    stats: Stats::default(),
                    message: String::new(),
                    failure_code: None,
                }),
            );
            Ok(())
        }
        fn cancel(&self, _id: Id) {}
        fn status(&self, _tokens: &mut [u32]) -> Status {
            Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
            None
        }
    }

    /// Upstream: `ocr/page_markdown_test.zig:31  test "ocr mistral: a page-Markdown reader's page markdown is the chat route's reply for the same image and prompt"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ocr_page_markdown_reader_markdown_is_the_chat_routes_reply_for_the_same_image_and_prompt() {
        let reply = "# Invoice 0042\n\n- Apples: 3\n- Pears: 5\n\n| Item | Qty |\n| --- | --- |\n| Apples | 3 |\n\nArea $\\pi r^2$, `code`\n";
        let engine = Arc::new(PageEngine {
            replies: Mutex::new(std::collections::VecDeque::from([
                reply.to_string(),
                reply.to_string(),
            ])),
            reader: PageOcr {
                prompt: "Text Recognition:".into(),
                whole_page: true,
            },
        });
        let tokenizer = byte_tokenizer(true);
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir("page_markdown")).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let mut config = crate::Config::new("m".into());
        config.enable_thinking = false;
        config.use_drafts = false;
        let state = Arc::new(crate::state::AppState::new(config).with_engine(engine, text));
        let png = crate::ocr::test_support::png(40, 20);
        let url = crate::pdf::make_data_url("image/png", &png);
        let ocr_body = serde_json::json!({
            "model": "m",
            "document": {"type": "image_url", "image_url": url},
        });
        let (status, ocr) = send(
            state.clone(),
            "/v1/ocr",
            Some("application/json"),
            serde_json::to_vec(&ocr_body).unwrap(),
        )
        .await;
        assert_eq!(status, 200, "{ocr}");
        let chat_body = serde_json::json!({
            "model": "m",
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "Text Recognition:"},
            ]}],
        });
        let (status, chat) = send(
            state,
            "/v1/chat/completions",
            Some("application/json"),
            serde_json::to_vec(&chat_body).unwrap(),
        )
        .await;
        assert_eq!(status, 200, "{chat}");
        let content = chat["choices"][0]["message"]["content"].as_str().unwrap();
        assert_eq!(content, reply);
        let page = &ocr["pages"][0];
        // the page markdown is the reply byte for byte, only trimmed; a reader
        // without boxes gives no blocks
        assert_eq!(
            page["markdown"].as_str().unwrap(),
            reply.trim_matches(|c: char| c.is_ascii_whitespace())
        );
        assert_eq!(page["blocks"].as_array().unwrap().len(), 0);
        assert_eq!(page["tables"].as_array().unwrap().len(), 0);
    }

    /// Port of `ocr/prompt_ids_test.zig`: a page's OCR prompt ids equal a
    /// chat request's for the same image and reader prompt, thinking off.
    const DOTS_PROMPT_EXACT: &str = "Give the layout of this document image: every layout element's bbox, its category and the text inside the bbox.\n\n1. Bbox: [x1, y1, x2, y2]\n\n2. Category: one of ['Caption', 'Footnote', 'Formula', 'List-item', 'Page-footer', 'Page-header', 'Picture', 'Section-header', 'Table', 'Text', 'Title'].\n\n3. Text:\n    - Picture: leave the text field out.\n    - Formula: write it as LaTeX.\n    - Table: write it as HTML.\n    - Every other category: write it as Markdown.\n\n4. Copy the text exactly as printed, with no translation, and list the elements in reading order.\n\n5. Answer with a single JSON object and nothing else.\n";
    const GLM_PROMPT: &str = "Text Recognition:";

    struct NoBlocksOcr {
        prompt: String,
    }
    impl Ocr for NoBlocksOcr {
        fn prompt(&self) -> &str {
            &self.prompt
        }
        fn geometry(&self) -> Geometry {
            Geometry::Block
        }
        fn parse(&self, _text: &[u8], _original: Size, _frame: Size) -> Result<Vec<OcrBlock>, ParseError> {
            Ok(Vec::new())
        }
    }

    struct Recorded {
        prompt: Vec<u32>,
        images: Vec<(u64, u32, u32)>,
        greedy: bool,
    }

    struct Recorder {
        reader: String,
        seen: Mutex<Vec<Recorded>>,
    }
    impl Recorder {
        fn engine(self: &Arc<Self>) -> Arc<dyn Engine> {
            Arc::clone(self) as Arc<dyn Engine>
        }
    }
    impl Engine for Recorder {
        fn info(&self) -> Info {
            Info {
                context_window: 1 << 16,
                vision: Some(Arc::new(RecorderVision) as Arc<dyn Vision>),
                ocr: Some(Arc::new(NoBlocksOcr {
                    prompt: self.reader.clone(),
                }) as Arc<dyn Ocr>),
                ..Info::default()
            }
        }
        fn submit(
            &self,
            id: Id,
            request: Box<EngineRequest<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            self.seen.lock().unwrap().push(Recorded {
                prompt: request.prompt.to_vec(),
                images: request
                    .images
                    .iter()
                    .map(|im| (im.hash, im.at, im.tokens))
                    .collect(),
                greedy: request.sampling.is_none(),
            });
            let tokens = [b'o' as u32, b'k' as u32];
            sink.event(id, Event::Prefilled(0));
            sink.event(id, Event::Tokens(&tokens));
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: Reason::Stop,
                    stats: Stats::default(),
                    message: String::new(),
                    failure_code: None,
                }),
            );
            Ok(())
        }
        fn cancel(&self, _id: Id) {}
        fn status(&self, _tokens: &mut [u32]) -> Status {
            Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
            None
        }
    }

    struct RecorderVision;
    impl Vision for RecorderVision {
        fn prepare(&self, bytes: &[u8], _max_tokens: u32) -> Result<PreparedImage, PrepareError> {
            let mut hash: u64 = 0xcbf29ce484222325;
            for &b in bytes {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x100000001b3);
            }
            Ok(PreparedImage {
                pixels: Vec::new(),
                gh: 1,
                gw: 1,
                tokens: 1,
                hash,
                frame: Some(Size { width: 32, height: 16 }),
                ..Default::default()
            })
        }
        fn image_token(&self) -> u32 {
            256
        }
        fn image_tokens(&self) -> u32 {
            64
        }
        fn max_images(&self) -> u32 {
            4
        }
    }

    fn chat_body(url: &str, prompt: &str, thinking_off: bool) -> Vec<u8> {
        let mut body = serde_json::json!({
            "model": "m",
            "temperature": 0,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt},
            ]}],
        });
        if thinking_off {
            body["chat_template_kwargs"] = serde_json::json!({"enable_thinking": false});
        }
        serde_json::to_vec(&body).unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ocr_prompt_ids_a_pages_prompt_ids_equal_a_chat_requests_for_the_same_image_and_reader_prompt() {
        // pinned prompts (families/dots_mocr/prompt.txt and glm_ocr/ocr.zig)
        let mut digest = <sha2::Sha256 as sha2::Digest>::new();
        sha2::Digest::update(&mut digest, DOTS_PROMPT_EXACT.as_bytes());
        let hex: String = sha2::Digest::finalize(digest)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(hex, "c06a55ac6420f7b725306c52be3c5fe0822c0ae80b2a8565fc07607d9d0f5308");
        let mut digest = <sha2::Sha256 as sha2::Digest>::new();
        sha2::Digest::update(&mut digest, GLM_PROMPT.as_bytes());
        let hex: String = sha2::Digest::finalize(digest)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(hex, "77e8207573e1b8ba857d25db3a5080ae8651d6ddc2ea79007af5ca7958b80017");

        let png = crate::ocr::test_support::png(32, 16);
        let url = crate::pdf::make_data_url("image/png", &png);
        for prompt in [DOTS_PROMPT_EXACT, GLM_PROMPT] {
            let recorder = Arc::new(Recorder {
                reader: prompt.to_string(),
                seen: Mutex::new(Vec::new()),
            });
            let tokenizer = byte_tokenizer(true);
            let dir = fixture_dir("prompt_ids");
            std::fs::write(
                dir.join("chat_template.jinja"),
                "{{ 'T' if enable_thinking else 't' }}{% for m in messages %}{% if m['role'] == 'user' %}{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for p in m['content'] %}{% if p['type'] == 'text' %}{{ p['text'] }}{% elif p['type'] == 'image_url' or p['type'] == 'image' %}<|image|>{% endif %}{% endfor %}{% endif %}{% endif %}{% endfor %}",
            )
            .unwrap();
            let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
            let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
            let mut config = crate::Config::new("m".into());
            config.enable_thinking = true;
            config.use_drafts = false;
            let state = Arc::new(crate::state::AppState::new(config).with_engine(recorder.engine(), text));
            let ocr_body = serde_json::json!({
                "model": "m",
                "document": {"type": "image_url", "image_url": url},
            });
            let (status, body) = send(
                Arc::clone(&state),
                "/v1/ocr",
                Some("application/json"),
                serde_json::to_vec(&ocr_body).unwrap(),
            )
            .await;
            assert_eq!(status, 200, "{body}");
            let (status, body) = send(
                Arc::clone(&state),
                "/v1/chat/completions",
                Some("application/json"),
                chat_body(&url, prompt, true),
            )
            .await;
            assert_eq!(status, 200, "{body}");
            let (status, _) = send(
                state,
                "/v1/chat/completions",
                Some("application/json"),
                chat_body(&url, prompt, false),
            )
            .await;
            assert_eq!(status, 200);
            let seen = recorder.seen.lock().unwrap();
            assert_eq!(seen.len(), 3);
            let (ocr, chat, thinking_on) = (&seen[0], &seen[1], &seen[2]);
            assert_eq!(chat.prompt, ocr.prompt);
            assert_eq!(ocr.images.len(), 1);
            assert_eq!(chat.images.len(), ocr.images.len());
            assert_eq!(chat.images[0], ocr.images[0]);
            assert!(ocr.greedy && chat.greedy);
            // the comparison is sensitive: thinking on renders other ids
            assert_ne!(thinking_on.prompt, ocr.prompt);
        }
    }

    /// Upstream: `ocr/mistral_sdk_test.zig:85  test "ocr mistral sdk: the Python SDK's own request gets a reply its models parse, with no unknown block"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ocr_mistral_sdk_the_python_sdks_own_request_gets_a_reply_its_models_parse() {
        const SDK_BODY: &str =
            include_str!("../../fixtures/ocr-fix/mistral-python-3.7.0-ocr-image.json");
        let page_text = "page_header 0 0 100 4\nReport head\n;;\ntitle 4 4 96 8\n# Title\n;;\nsection_header 4 8 96 11\n## Section\n;;\ntext 4 11 96 15\nBody **text**.\n;;\nlist 4 15 96 19\n- one\n- two\n;;\ntable 4 19 96 27\n<table><tr><th>a</th><th>b</th></tr><tr><td colspan=\"2\">w</td></tr></table>\n;;\nformula 4 27 96 31\n$$\nE=mc^2\n$$\n;;\ncode 4 31 96 35\n```\nx = 1\n```\n;;\ncaption 4 35 50 38\nFigure 1\n;;\nfootnote 4 38 50 41\n1. A note\n;;\npicture 60 30 96 46\n\n;;\npage_footer 0 46 100 50\nPage 1";
        let state = harness("mistral_sdk", page_text);
        // the model list includes the SDK's canonical id so reply_model echoes it
        let mut state = state;
        {
            let st = Arc::get_mut(&mut state).unwrap();
            st.config.model_ids = vec!["m".into(), "mistral-ocr-latest".into()];
        }
        let (status, r) = send(
            state,
            "/v1/ocr",
            Some("application/json"),
            SDK_BODY.as_bytes().to_vec(),
        )
        .await;
        if status == 400 {
            // only a host without libjpeg-turbo, which include_image_base64
            // needs, skips (upstream's SkipZigTest)
            assert!(r.to_string().contains("libjpeg-turbo"), "{r}");
            return;
        }
        assert_eq!(status, 200, "{r}");
        fn keys(o: &Value, allowed: &[&str], required: &[&str]) {
            let obj = o.as_object().expect("object");
            for k in obj.keys() {
                assert!(allowed.contains(&k.as_str()), "unknown SDK key {k}");
            }
            for k in required {
                assert!(obj.contains_key(*k), "missing SDK key {k}");
            }
        }
        fn one_of(s: &str, set: &[&str]) -> bool {
            set.contains(&s)
        }
        keys(
            &r,
            &["pages", "model", "usage_info", "document_annotation"],
            &["pages", "model", "usage_info"],
        );
        assert_eq!(r["model"], "mistral-ocr-latest");
        assert!(r["document_annotation"].is_null());
        keys(&r["usage_info"], &["pages_processed", "doc_size_bytes"], &["pages_processed"]);
        assert!(r["usage_info"]["pages_processed"].is_i64());
        assert!(r["usage_info"]["doc_size_bytes"].is_null() || r["usage_info"]["doc_size_bytes"].is_i64());
        let pages = r["pages"].as_array().unwrap();
        assert_eq!(pages.len(), 1);
        let page = &pages[0];
        keys(
            page,
            &[
                "index", "markdown", "images", "dimensions", "tables", "hyperlinks",
                "header", "footer", "confidence_scores", "blocks",
            ],
            &["index", "markdown", "images", "dimensions"],
        );
        assert!(page["index"].is_i64());
        assert!(page["markdown"].is_string());
        assert!(page["images"].is_array() && page["tables"].is_array());
        assert!(page.get("hyperlinks").is_none());
        let dims = &page["dimensions"];
        keys(dims, &["dpi", "height", "width"], &["dpi", "height", "width"]);
        for k in ["dpi", "height", "width"] {
            assert!(dims[k].is_i64(), "{k}");
        }
        assert_eq!(dims["width"], 48);
        let blocks = page["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 12);
        let block_types = [
            "aside_text", "caption", "code", "equation", "footer", "header", "image",
            "list", "references", "signature", "table", "text", "title",
        ];
        let box_keys = ["top_left_x", "top_left_y", "bottom_right_x", "bottom_right_y"];
        let mut seen: Vec<&str> = Vec::new();
        for b in blocks {
            let kind = b["type"].as_str().expect("block type");
            assert!(one_of(kind, &block_types), "unknown block type {kind}");
            let extra = if kind == "image" {
                vec!["image_id"]
            } else if kind == "table" {
                vec!["table_id"]
            } else {
                Vec::new()
            };
            keys(
                b,
                &[
                    "top_left_x", "top_left_y", "bottom_right_x", "bottom_right_y",
                    "content", "confidence_scores", "type", "image_id", "table_id",
                ],
                &[
                    "top_left_x", "top_left_y", "bottom_right_x", "bottom_right_y",
                    "content", "type",
                ],
            );
            for k in ["image_id", "table_id"] {
                if b.get(k).is_some() {
                    assert!(extra.contains(&k), "{kind} carries {k}");
                }
            }
            for k in box_keys {
                assert!(b[k].is_i64(), "{k}");
            }
            if !seen.contains(&kind) {
                seen.push(kind);
            }
        }
        assert_eq!(seen.len(), 10);
    }

    /// Port-added: the OCR Mistral route resolves the API key's salt with the
    /// matched digest under `--cache-salt-per-key` and salts every page's
    /// request (upstream `ocr/mistral.zig:45` `ofRequest(srv, 0,
    /// conn.key_digest)`; the host route half of `cache_salt_test.zig:500`).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn port_added_ocr_mistral_route_salts_pages_by_matched_key() {
        let engine = Arc::new(FakeEngine {
            replies: Mutex::new(std::collections::VecDeque::from([
                "text 0 0 100 50\nHello".to_string(),
                "text 0 0 100 50\nHello".to_string(),
                "text 0 0 100 50\nHello".to_string(),
            ])),
            vision: true,
            ocr: true,
            seen: Mutex::new(Vec::new()),
        });
        let tokenizer = byte_tokenizer(true);
        let dir = fixture_dir("mistral_salt");
        // A leading text token before the image, as the upstream OCR harness
        // renders "a#b": the first cache-key word is the text token, not the
        // image row marker.
        std::fs::write(dir.join("chat_template.jinja"), "a<|image|>b").unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let mut config = crate::Config::new("m".into());
        config.enable_thinking = false;
        config.use_drafts = false;
        config.cache_salt_per_key = true;
        let auth = crate::auth::Auth::init(
            &["sk-one".into(), "sk-two".into()],
            "",
            None,
            false,
        )
        .unwrap();
        let state = Arc::new(
            crate::state::AppState::new(config)
                .with_auth(auth)
                .with_engine(engine.clone() as Arc<dyn Engine>, text),
        );
        let png = crate::ocr::test_support::png(4, 3);
        let url = crate::pdf::make_data_url("image/png", &png);
        let body = serde_json::json!({
            "model": "m",
            "document": {"type": "image_url", "image_url": url},
        });
        for key in ["sk-one", "sk-one", "sk-two"] {
            let app = crate::routes::router(state.clone());
            let response = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/ocr")
                        .header("content-type", "application/json")
                        .header("authorization", format!("Bearer {key}"))
                        .body(Body::from(serde_json::to_vec(&body).unwrap()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status().as_u16();
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
        }
        let seen = engine.seen.lock().unwrap();
        assert_eq!(seen.len(), 3);
        assert!(seen[0].1 && seen[1].1 && seen[2].1);
        assert_eq!(seen[0].2, seen[1].2, "the same key salts together");
        assert_ne!(seen[0].2, seen[2].2, "two keys salt apart");
        assert_eq!(seen[0].0, seen[1].0);
        assert_ne!(seen[0].0, seen[2].0);
        assert_ne!(seen[0].0[0] & 0x8000_0000, 0);
    }


    /// Upstream `cache_salt_test.zig:428`'s `RouteCache` reader: one text block
    /// whose content is the generated source (`"x"`).
    struct RouteOcr;
    impl Ocr for RouteOcr {
        fn prompt(&self) -> &str {
            "Read the page."
        }
        fn geometry(&self) -> Geometry {
            Geometry::Block
        }
        fn parse(&self, text: &[u8], _original: Size, _frame: Size) -> Result<Vec<OcrBlock>, ParseError> {
            Ok(vec![OcrBlock {
                content: text.to_vec(),
                quad: Some([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
                kind: tensorfold_engine::ocr::Kind::Text,
            }])
        }
    }

    /// Upstream `cache_salt_test.zig:428`'s `RouteCache`: a cache-capable
    /// engine that keeps every request's cache key and reports a real hit (the
    /// prompt length) only for a key it already holds, always answering one
    /// `x` token.
    struct RouteCacheEngine {
        keys: Mutex<Vec<Vec<u32>>>,
        hits: Mutex<Vec<u32>>,
    }

    impl RouteCacheEngine {
        fn new() -> std::sync::Arc<Self> {
            std::sync::Arc::new(RouteCacheEngine {
                keys: Mutex::new(Vec::new()),
                hits: Mutex::new(Vec::new()),
            })
        }

        fn len(&self) -> usize {
            self.hits.lock().unwrap().len()
        }

        fn isolated(&self, from: usize, count: usize, resumed: bool) {
            let hits = self.hits.lock().unwrap();
            assert_eq!(from + count, hits.len());
            for hit in &hits[from..] {
                assert_eq!(
                    *hit > 0,
                    resumed,
                    "hit {hit} resumed={} expected {resumed}",
                    *hit > 0
                );
            }
        }
    }

    impl Engine for RouteCacheEngine {
        fn info(&self) -> Info {
            Info {
                context_window: 4096,
                prompt_cache: true,
                cache_salt: true,
                vision: Some(std::sync::Arc::new(FakeVision {
                    frame: Some(Size {
                        width: 100,
                        height: 50,
                    }),
                }) as std::sync::Arc<dyn Vision>),
                ocr: Some(std::sync::Arc::new(RouteOcr) as std::sync::Arc<dyn Ocr>),
                ..Info::default()
            }
        }

        fn submit(
            &self,
            id: Id,
            request: Box<EngineRequest<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            let key = request.cache_key();
            let hit = {
                let mut keys = self.keys.lock().unwrap();
                let mut hit: u32 = 0;
                for known in keys.iter() {
                    if known.as_slice() == key {
                        hit = request.prompt.len() as u32;
                        break;
                    }
                }
                if hit == 0 {
                    keys.push(key.to_vec());
                }
                hit
            };
            self.hits.lock().unwrap().push(hit);
            sink.event(id, Event::Prefilled(hit));
            sink.event(id, Event::Tokens(&[b'x' as u32]));
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: Reason::Stop,
                    stats: Stats::default(),
                    message: String::new(),
                    failure_code: None,
                }),
            );
            Ok(())
        }

        fn cancel(&self, _id: Id) {}
        fn status(&self, _tokens: &mut [u32]) -> Status {
            Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
            None
        }
    }

    /// Mirrors `cache_salt_test.zig:500  test "cache salt isolation: two keys
    /// OCR pages never resume each other and each key resumes its own page"`.
    ///
    /// Labelled adaptation: the upstream `harness.Wire` connection becomes the
    /// axum `/v1/ocr` route with the authenticated API key; the upstream
    /// `harness.text()` `"a#b"` render is the port's `a<|image|>b` template
    /// (leading text token before the image row marker). Each request is one
    /// salted page generation; the cache hits follow the same key order and
    /// the page Markdown is stable, contains `x`, and equals the first reply.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn route_envelope_two_keys_ocr_pages_never_resume_each_other() {
        let engine = RouteCacheEngine::new();
        let tokenizer = byte_tokenizer(true);
        let dir = std::env::temp_dir().join(format!(
            "tf-ocr-cache-salt-route-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), "a<|image|>b").unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let mut config = crate::Config::new("m".into());
        config.enable_thinking = false;
        config.use_drafts = false;
        config.cache_salt_per_key = true;
        let auth = crate::auth::Auth::init(
            &["sk-one".into(), "sk-two".into()],
            "",
            None,
            false,
        )
        .unwrap();
        let state = std::sync::Arc::new(
            crate::state::AppState::new(config)
                .with_auth(auth)
                .with_engine(engine.clone() as std::sync::Arc<dyn Engine>, text),
        );
        let png = crate::ocr::test_support::png(4, 3);
        let url = crate::pdf::make_data_url("image/png", &png);
        let body = serde_json::json!({
            "model": "m",
            "document": {"type": "image_url", "image_url": url},
        });
        let body = serde_json::to_vec(&body).unwrap();
        let mut first: Option<String> = None;
        for (key, resumed) in [
            ("sk-one", false),
            ("sk-one", true),
            ("sk-two", false),
            ("sk-two", true),
            ("sk-one", true),
        ] {
            let from = engine.len();
            let app = crate::routes::router(state.clone());
            let response = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/ocr")
                        .header("content-type", "application/json")
                        .header("authorization", format!("Bearer {key}"))
                        .body(Body::from(body.clone()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status().as_u16();
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
            engine.isolated(from, 1, resumed);
            let reply: Value = serde_json::from_slice(&bytes).unwrap();
            let markdown = reply["pages"][0]["markdown"]
                .as_str()
                .expect("pages[0].markdown")
                .to_string();
            assert!(markdown.contains('x'), "{markdown}");
            if let Some(expected) = &first {
                assert_eq!(expected, &markdown);
            } else {
                first = Some(markdown);
            }
        }
    }

}
