//! POST /rerank and /v1/rerank (and the shared `/v2/rerank` alias): each
//! document rendered through the checkpoint template and scored by the
//! engine's decide/score hooks.
//!
//! Port of `zig/src/server/rerank.zig`'s `replyOptions`, `validate`, `ready`,
//! `frameOf`, `prompt`, `build` and `meta` half. The request parser and
//! response helpers live in [`crate::rerank`]. The wider `score_routes.zig`
//! aliases (`/score`, `/v1/score`, TEI's `texts`) remain a documented gap.

use crate::errors::Refused;
use crate::rerank::{self, Ask, Scored};
use crate::state::AppState;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use std::sync::Arc;
use tensorfold_engine::decision::Decision;
use tensorfold_engine::{DecideError, ScoreError};

/// The paths this module answers.
pub fn route(path: &str) -> bool {
    matches!(path, "/rerank" | "/v1/rerank" | "/v2/rerank")
}

/// The route handler: parse the body, render and score, write the ranked
/// response in rerank.zig's shape.
pub async fn post(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> Response {
    let raw: Value = match crate::json_parse::parse(&body) {
        Ok(v) => v,
        Err(message) => return send_error(&Refused::request(message)),
    };
    match reply(&state, &raw, true) {
        Ok(out) => (
            StatusCode::OK,
            [("content-type", "application/json")],
            rerank::encode(&out),
        )
            .into_response(),
        Err(refused) => send_error(&refused),
    }
}

fn send_error(refused: &Refused) -> Response {
    let status = StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
    (
        status,
        [("content-type", "application/json")],
        rerank::encode(&rerank::error_body(refused)),
    )
        .into_response()
}

/// The scored reply, or the refusal (rerank.zig:64 `reply`/`replyOptions`).
pub fn reply(state: &AppState, body: &Value, truncate: bool) -> Result<Value, Refused> {
    let info = state
        .engine_info
        .clone()
        .unwrap_or_default();
    let Some(labels) = info.rerank else {
        return Err(Refused::request("this model is not a reranker"));
    };
    let Some(engine) = state.engine.as_ref() else {
        return Err(Refused::request("this model is not a reranker"));
    };
    let Some(text) = state.text.as_ref() else {
        return Err(Refused::request("this model is not a reranker"));
    };
    let mut ask = rerank::parse(body)?;
    ask.truncate = truncate;
    // every prompt checked before any GPU work; the trunk is the prefix all
    // share, each keeping its last token
    let mut first: Vec<u32> = Vec::new();
    let mut trunk = 0usize;
    let mut tokens = 0usize;
    for (i, doc) in ask.documents.iter().enumerate() {
        let ids = ready(state, text, &ask, doc, i)?;
        if i == 0 {
            trunk = ids.len().saturating_sub(1);
            first = ids;
        } else {
            let common = common_tokens(&first, &ids);
            trunk = trunk.min(ids.len().saturating_sub(1)).min(common);
        }
    }
    let count = ask.documents.len();
    let mut scored: Vec<Scored> = Vec::with_capacity(count);
    let mut logits = vec![0f64; 2 * count];
    if count == 0 {
        return build(state, text, &ask, &scored, tokens);
    }
    // one decision when the engine has the decide hook, else a score pass a
    // document; decide's Unsupported falls back to the per-document hook.
    let mut decided = false;
    {
        let mut tails: Vec<Vec<u32>> = Vec::with_capacity(count);
        for (i, doc) in ask.documents.iter().enumerate() {
            let ids = ready(state, text, &ask, doc, i)?;
            // a template that reads the clock may render another prompt now:
            // the trunk must still be its prefix
            if ids.len() <= trunk || ids.get(..trunk) != first.get(..trunk) {
                return Err(Refused::request(format!(
                    "document {i}: the chat template rendered another prompt on its second pass"
                )));
            }
            tokens += ids.len();
            tails.push(ids[trunk..].to_vec());
        }
        let branches: Vec<&[u32]> = tails.iter().map(|t| t.as_slice()).collect();
        let counts = vec![2usize; count];
        let mut pairs: Vec<u32> = Vec::with_capacity(2 * count);
        for _ in 0..count {
            pairs.push(labels.yes);
            pairs.push(labels.no);
        }
        let mut d = Decision {
            trunk: &first[..trunk],
            at: 0,
            pictures: &[],
            branches: &branches,
            counts: &counts,
            labels: &pairs,
            logits: &mut logits,
            read: 0,
            problem: String::new(),
        };
        match engine.decide(&mut d) {
            Ok(()) => decided = true,
            Err(DecideError::Unsupported) => {}
            Err(DecideError::Refused) => {
                return Err(Refused::request(if d.problem.is_empty() {
                    "the engine refused this rerank request".to_string()
                } else {
                    d.problem.clone()
                }));
            }
            Err(DecideError::Failed) => {
                return Err(Refused::server("rerank inference failed"));
            }
        }
    }
    if !decided {
        tokens = 0;
        for (i, doc) in ask.documents.iter().enumerate() {
            let ids = ready(state, text, &ask, doc, i)?;
            tokens += ids.len();
            let out = &mut logits[2 * i..2 * i + 2];
            match engine.score(&ids, &[labels.yes, labels.no], out, false) {
                Ok(_) => {}
                Err(ScoreError::Unsupported) => {
                    return Err(Refused::request("this engine does not score labels"));
                }
                Err(ScoreError::Failed) => {
                    return Err(Refused::server("rerank inference failed"));
                }
            }
        }
    }
    for i in 0..count {
        let yes = logits[2 * i];
        let no = logits[2 * i + 1];
        scored.push(rerank::score_row(yes, no)?);
    }
    build(state, text, &ask, &scored, tokens)
}

/// Check a request's shape and every rendered prompt before any engine work
/// (`rerank.zig:64`'s `validate` half).
pub(crate) fn validate(
    state: &AppState,
    body: &Value,
    truncate: bool,
) -> Result<Ask, Refused> {
    let info = state.engine_info.clone().unwrap_or_default();
    if info.rerank.is_none()
        || state.engine.is_none()
        || state.text.is_none()
    {
        return Err(Refused::request("this model is not a reranker"));
    }
    let text = state.text.as_ref().expect("checked above");
    let mut ask = rerank::parse(body)?;
    ask.truncate = truncate;
    for (i, doc) in ask.documents.iter().enumerate() {
        ready(state, text, &ask, doc, i)?;
    }
    Ok(ask)
}

fn common_tokens(x: &[u32], y: &[u32]) -> usize {
    let mut n = 0usize;
    while n < x.len().min(y.len()) && x[n] == y[n] {
        n += 1;
    }
    n
}

/// The template's tail after the document, from probe documents "0" and
/// "1": the shared trailing tokens a cut keeps whole.
#[derive(Clone)]
struct Frame {
    p0: Vec<u32>,
    p1: Vec<u32>,
    suffix: usize,
}

fn frame_of(state: &AppState, text: &crate::Text, ask: &Ask) -> Result<Frame, Refused> {
    let p0 = prompt(state, text, ask, "0")?;
    let p1 = prompt(state, text, ask, "1")?;
    let both = p0.len().min(p1.len());
    let mut suffix = 0usize;
    while suffix < both
        && p0[p0.len() - 1 - suffix] == p1[p1.len() - 1 - suffix]
    {
        suffix += 1;
    }
    if suffix == 0 || suffix >= both {
        return Err(Refused::request(
            "this chat template has no fixed tail after the document to cut its content before",
        ));
    }
    Ok(Frame { p0, p1, suffix })
}

/// Document `i`'s prompt as scored: past max_length its content loses its
/// last tokens (rerank.zig:333 `ready`).
fn ready(
    state: &AppState,
    text: &crate::Text,
    ask: &Ask,
    document: &str,
    i: usize,
) -> Result<Vec<u32>, Refused> {
    let mut ids = prompt(state, text, ask, document)?;
    if ids.is_empty() {
        return Err(Refused::request(format!(
            "document {i}: the chat template renders no tokens"
        )));
    }
    let cap = ask.max_length;
    if ids.len() > cap {
        if !ask.truncate {
            return Err(Refused::request(format!(
                "document {i}: the prompt has {} tokens, past max_length {cap}, and truncation is disabled",
                ids.len()
            )));
        }
        let f = frame_of(state, text, ask)?;
        if cap <= f.suffix || cap > ids.len() {
            return Err(Refused::request(format!(
                "document {i}: the prompt has {} tokens, past max_length {cap}, and this chat template has no fixed tail after the document to cut its content before",
                ids.len()
            )));
        }
        let start = common_tokens(&ids, &f.p0).min(common_tokens(&ids, &f.p1));
        if cap <= start + f.suffix {
            return Err(Refused::request(format!(
                "document {i}: max_length {cap} leaves no room for the document; the prompt without it takes {} tokens",
                start + f.suffix
            )));
        }
        let mut cut = Vec::with_capacity(cap);
        cut.extend_from_slice(&ids[..cap - f.suffix]);
        cut.extend_from_slice(&ids[ids.len() - f.suffix..]);
        ids = cut;
    }
    let window = state
        .engine_info
        .as_ref()
        .map_or(0, |info| info.context_window as usize);
    if window > 0 && ids.len() > window {
        return Err(Refused::context_length(format!(
            "document {i}: the prompt has {} tokens, which does not fit the context length of {window} tokens",
            ids.len()
        )));
    }
    Ok(ids)
}

/// The checkpoint template over `[system?, query, document]`; the request's
/// text is encoded as plain text (rerank.zig:366 `prompt`).
fn prompt(
    state: &AppState,
    text: &crate::Text,
    ask: &Ask,
    document: &str,
) -> Result<Vec<u32>, Refused> {
    let _ = state;
    let mut messages: Vec<Value> = Vec::new();
    if let Some(ins) = &ask.instruct {
        messages.push(json!({"role": "system", "content": ins}));
    }
    messages.push(json!({"role": "query", "content": ask.query}));
    messages.push(json!({"role": "document", "content": document}));
    let rendered = text
        .template
        .render(
            &messages,
            tensorfold_core::RenderOptions {
                add_generation_prompt: true,
                enable_thinking: false,
                reasoning_effort: None,
                tools: None,
            },
        )
        .map_err(|e| Refused::request(format!("the chat template failed: {e}")))?;
    Ok(text.tokenizer.encode(&rendered))
}

/// #1895's shape: `results` best first (equal scores in request order, cut
/// to top_n), then `usage` (rerank.zig:396 `build`).
fn build(
    state: &AppState,
    text: &crate::Text,
    ask: &Ask,
    scored: &[Scored],
    tokens: usize,
) -> Result<Value, Refused> {
    let order = rerank::order_results(scored, ask.top_n);
    let mut results: Vec<Value> = Vec::with_capacity(order.len());
    for &i in &order {
        let mut item = Map::new();
        item.insert("index".into(), json!(i));
        item.insert("relevance_score".into(), json!(scored[i].score));
        if ask.return_documents {
            item.insert("document".into(), ask.given[i].clone());
        }
        if ask.return_logits || ask.return_ids {
            let ids = if ask.return_ids {
                ready(state, text, ask, &ask.documents[i], i)?
            } else {
                Vec::new()
            };
            let mut meta = Map::new();
            if ask.return_logits {
                meta.insert("logit_yes".into(), json!(scored[i].yes));
                meta.insert("logit_no".into(), json!(scored[i].no));
            }
            if ask.return_ids {
                meta.insert(
                    "prompt_token_ids".into(),
                    Value::Array(ids.into_iter().map(|t| json!(t)).collect()),
                );
            }
            item.insert("meta_info".into(), Value::Object(meta));
        }
        results.push(Value::Object(item));
    }
    let mut usage = Map::new();
    usage.insert("total_tokens".into(), json!(tokens));
    let mut out = Map::new();
    out.insert("results".into(), Value::Array(results));
    out.insert("usage".into(), Value::Object(usage));
    Ok(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use std::sync::Mutex;
    use tensorfold_engine::engine::{Info, Memory, Status};
    use tensorfold_engine::{EventSink, Rerank};

    struct FakeRerank {
        use_decide: bool,
        seen: Mutex<Vec<Vec<u32>>>,
    }

    impl FakeRerank {
        fn fake(use_decide: bool) -> Arc<dyn tensorfold_engine::Engine> {
            Arc::new(FakeRerank {
                use_decide,
                seen: Mutex::new(Vec::new()),
            })
        }
    }

    impl tensorfold_engine::Engine for FakeRerank {
        fn info(&self) -> Info {
            Info {
                text_generation: false,
                rerank: Some(Rerank { yes: 10, no: 11 }),
                ..Info::default()
            }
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
        fn score(
            &self,
            prompt: &[u32],
            _labels: &[u32],
            logits: &mut [f64],
            _mass: bool,
        ) -> Result<f64, ScoreError> {
            self.seen.lock().unwrap().push(prompt.to_vec());
            // Higher score for a document containing more bytes.
            let n = prompt.len() as f64;
            logits[0] = n;
            logits[1] = 0.0;
            Ok(0.0)
        }
        fn decide(&self, d: &mut Decision<'_>) -> Result<(), DecideError> {
            if !self.use_decide {
                return Err(DecideError::Unsupported);
            }
            for (i, branch) in d.branches.iter().enumerate() {
                d.logits[2 * i] = (d.trunk.len() + branch.len()) as f64;
                d.logits[2 * i + 1] = 0.0;
            }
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

    fn state_with(engine: Arc<dyn tensorfold_engine::Engine>) -> Arc<AppState> {
        let tokenizer = byte_tokenizer();
        let dir = std::env::temp_dir().join(format!(
            "tf-rerank-route-{}-{}",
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
            "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}",
        )
        .unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        Arc::new(AppState::new(crate::Config::new("m".into())).with_engine(engine, text))
    }

    use tower::util::ServiceExt;

    async fn ask(state: Arc<AppState>, body: &str) -> (StatusCode, Value) {
        let app = crate::routes::router(state);
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/v1/rerank")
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
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    /// Port-added: the score fallback ranks a longer document first and
    /// carries the requested document/ids (mirrors `rerank_test.zig`'s
    /// scoring walks over the engine score hook).
    #[tokio::test]
    async fn rerank_scores_documents_and_returns_best_first() {
        let state = state_with(FakeRerank::fake(false));
        let (status, json) = ask(
            state,
            r#"{"query":"what","documents":["a","bbbbbb"]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["results"][0]["index"], 1);
        assert_eq!(json["results"][0]["document"], "bbbbbb");
        assert_eq!(json["results"][1]["index"], 0);
        assert!(json["usage"]["total_tokens"].as_u64().unwrap() > 0);
    }

    /// Port-added: the decide hook scores one decision with a shared trunk
    /// and returns the same ranked shape with logits/ids when asked.
    #[tokio::test]
    async fn rerank_decide_scores_branches_and_returns_meta() {
        let state = state_with(FakeRerank::fake(true));
        let (status, json) = ask(
            state,
            r#"{"query":"what","documents":["a","bbb"],"return_logits":true,"return_prompt_token_ids":true}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let first = &json["results"][0];
        assert_eq!(first["index"], 1);
        assert!(first["meta_info"]["logit_yes"].is_number());
        assert!(first["meta_info"]["prompt_token_ids"].is_array());
    }

    /// Port-added: a non-reranker refuses and malformed bodies keep the
    /// rerank error envelope.
    #[tokio::test]
    async fn non_reranker_and_malformed_bodies_refuse() {
        let state = Arc::new(AppState::new(crate::Config::new("m".into())));
        let (status, json) = ask(state, r#"{"query":"q","documents":["d"]}"#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json["error"]["message"], "this model is not a reranker");
        let state = state_with(FakeRerank::fake(false));
        let (status, json) = ask(state, r#"{"query":"","documents":["d"]}"#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json["error"]["message"], "Query cannot be empty");
    }
}
