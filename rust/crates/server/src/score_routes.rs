//! Score and rerank wire formats translated onto the existing reranker
//! prompt and score hooks.
//!
//! Port of `zig/src/server/score_routes.zig` (235 lines): the pair-score
//! aliases (`/score`, `/v1/score`), TEI's `texts` shape on `/rerank` and
//! `/v1/rerank`, Cohere's `/v2/rerank` envelope, and the legacy rerank body
//! unchanged through `rerank_route::reply`.

use crate::errors::Refused;
use crate::rerank;
use crate::state::AppState;
use axum::body::Bytes;
use axum::extract::{OriginalUri, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use std::sync::Arc;

/// The paths this module answers (upstream `score_routes.zig:12 route`).
pub fn route(path: &str) -> bool {
    matches!(
        path,
        "/score" | "/v1/score" | "/rerank" | "/v1/rerank" | "/v2/rerank"
    )
}

/// The route's HTTP answer: one reader and the envelope of the shape chosen
/// (upstream `score_routes.zig:17 post`).
pub async fn post(
    State(state): State<Arc<AppState>>,
    OriginalUri(uri): OriginalUri,
    body: Bytes,
) -> Response {
    let raw: Value = match crate::json_parse::parse(&body) {
        Ok(v) => v,
        Err(message) => return send_error(&Refused::request(message)),
    };
    match reply(&state, uri.path(), &raw) {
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

/// `path`'s shape as rerank's request, its scores read back unchanged into
/// that shape's response (upstream `score_routes.zig:44 reply`).
pub fn reply(state: &AppState, path: &str, body: &Value) -> Result<Value, Refused> {
    let score = path == "/score" || path == "/v1/score";
    let cohere = path == "/v2/rerank";
    let tei = !score
        && !cohere
        && crate::json::has(body, "texts")
        && !crate::json::has(body, "documents");
    if !score && !cohere && !tei {
        return crate::rerank_route::reply(state, body, true);
    }
    let reranker = state
        .engine_info
        .as_ref()
        .is_some_and(|i| i.rerank.is_some());
    if !reranker {
        return Err(Refused::request("this model is not a reranker"));
    }
    if !body.is_object() {
        return Err(Refused::request("body must be a JSON object"));
    }
    if let Some(model) = crate::json::field(body, "model") {
        let Some(name) = model.as_str() else {
            return Err(Refused::request("model must be a string"));
        };
        if !state.config.model_ids.iter().any(|id| id == name) {
            return Err(Refused::request("model is not served here"));
        }
    }
    for name in ["rank_fields", "max_tokens_per_doc", "priority"] {
        if crate::json::has(body, name) {
            return Err(Refused::request(format!("{name} is not supported")));
        }
    }
    if score {
        return scores(state, body);
    }
    let key = if tei { "texts" } else { "documents" };
    let docs = body
        .get(key)
        .ok_or_else(|| Refused::request(format!("{key} is required")))?;
    let Some(items) = docs.as_array() else {
        return Err(Refused::request(format!("{key} must be a non-empty list")));
    };
    if items.is_empty() {
        return Err(Refused::request(format!("{key} must be a non-empty list")));
    }
    let query = body
        .get("query")
        .ok_or_else(|| Refused::request("query is required"))?;
    non_empty_string(query, "query")?;
    for doc in items {
        if tei || !doc.is_object() {
            non_empty_string(doc, key)?;
        } else {
            let text = doc
                .get("text")
                .ok_or_else(|| Refused::request("documents: text is required"))?;
            non_empty_string(text, "documents.text")?;
        }
    }
    let count = top_n(body, items.len())?;
    let returned_field = if tei && crate::json::field(body, "return_text").is_some() {
        "return_text"
    } else {
        "return_documents"
    };
    let returned = strict_flag(body, returned_field, false)?;
    let raw = if tei {
        strict_flag(body, "raw_scores", false)?
    } else {
        false
    };
    if cohere && crate::json::has(body, "raw_scores") {
        return Err(Refused::request(
            "raw_scores is only supported by the TEI texts shape",
        ));
    }
    let truncate = if tei {
        strict_flag(body, "truncate", false)?
    } else {
        true
    };
    if let Some(direction) = crate::json::field(body, "truncation_direction") {
        let ok = direction
            .as_str()
            .is_some_and(|s| s == "Right" || s == "right");
        if !ok {
            return Err(Refused::request(
                "truncation_direction: only Right is supported",
            ));
        }
    }
    let docs_for_rerank = if tei {
        Value::Array(items.clone())
    } else {
        docs.clone()
    };
    let normalized = request(body, query, &docs_for_rerank, raw)?;
    crate::rerank_route::validate(state, &normalized, truncate)?;
    let ranked = crate::rerank_route::reply(state, &normalized, truncate)?;
    let rows = ranked
        .get("results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut translated: Vec<Value> = Vec::with_capacity(rows.len());
    for row in &rows {
        let index = row
            .get("index")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let probability = row
            .get("relevance_score")
            .cloned()
            .unwrap_or(Value::Null);
        let value = if raw {
            let meta = row.get("meta_info").unwrap_or(&Value::Null);
            json!(logit_difference(meta)?)
        } else {
            probability
        };
        let doc = items.get(index).unwrap_or(&Value::Null);
        let mut out = Map::new();
        out.insert("index".into(), json!(index));
        let score_key = if tei { "score" } else { "relevance_score" };
        out.insert(score_key.into(), value);
        if returned {
            if tei {
                out.insert("text".into(), doc.clone());
            } else if doc.is_object() {
                out.insert("document".into(), doc.clone());
            } else {
                out.insert("document".into(), json!({ "text": doc }));
            }
        }
        translated.push(Value::Object(out));
    }
    if raw {
        translated.sort_by(|x, y| {
            let xs = x.get("score").and_then(Value::as_f64).unwrap_or(0.0);
            let ys = y.get("score").and_then(Value::as_f64).unwrap_or(0.0);
            ys.total_cmp(&xs)
        });
    }
    let take = count.min(translated.len());
    if tei {
        return Ok(Value::Array(translated[..take].to_vec()));
    }
    let mut out = Map::new();
    out.insert(
        "id".into(),
        json!(format!("rerank-{}", state.next_request_id())),
    );
    out.insert("results".into(), Value::Array(translated[..take].to_vec()));
    out.insert(
        "meta".into(),
        json!({"api_version": {"version": "2"}}),
    );
    Ok(Value::Object(out))
}

fn non_empty_string(value: &Value, name: &str) -> Result<(), Refused> {
    match value.as_str() {
        Some(s) if !crate::reply_text::py_strip(s).is_empty() => Ok(()),
        _ => Err(Refused::request(format!(
            "{name} must be a non-empty string"
        ))),
    }
}

/// TEI's strict boolean (upstream `score_routes.zig:150 flag`: only a JSON
/// bool or null; malformed values refuse by field name).
fn strict_flag(body: &Value, name: &str, default: bool) -> Result<bool, Refused> {
    let Some(value) = crate::json::field(body, name) else {
        return Ok(default);
    };
    value
        .as_bool()
        .ok_or_else(|| Refused::request(format!("{name} must be a boolean")))
}

/// `top_n` as the score shapes read it: a positive JSON integer, clamped to
/// the document count (upstream `score_routes.zig:155 topN`).
fn top_n(body: &Value, maximum: usize) -> Result<usize, Refused> {
    let Some(value) = crate::json::field(body, "top_n") else {
        return Ok(maximum);
    };
    let n = match value {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if i <= 0 {
                    return Err(Refused::request("top_n must be a positive integer"));
                }
                (i as u64).min(usize::MAX as u64) as usize
            } else if let Some(u) = n.as_u64() {
                if u == 0 {
                    return Err(Refused::request("top_n must be a positive integer"));
                }
                usize::try_from(u).unwrap_or(usize::MAX)
            } else {
                let Some(f) = n.as_f64() else {
                    return Err(Refused::request("top_n must be a positive integer"));
                };
                if !f.is_finite() || f < 0.0 || f.fract() != 0.0 {
                    return Err(Refused::request("top_n must be a positive integer"));
                }
                if f == 0.0 {
                    return Err(Refused::request("top_n must be a positive integer"));
                }
                (f as u64).min(usize::MAX as u64) as usize
            }
        }
        _ => return Err(Refused::request("top_n must be a positive integer")),
    };
    Ok(n.min(maximum))
}

/// rerank's body for one query; document text is returned from the request
/// itself, so rerank sends none (upstream `score_routes.zig:173 request`).
fn request(body: &Value, query: &Value, documents: &Value, raw: bool) -> Result<Value, Refused> {
    let mut out = Map::new();
    out.insert("query".into(), query.clone());
    out.insert("documents".into(), documents.clone());
    out.insert("return_documents".into(), json!(false));
    out.insert("return_logits".into(), json!(raw));
    for key in ["instruction", "instruct", "max_length"] {
        if let Some(value) = body.get(key) {
            out.insert(key.into(), value.clone());
        }
    }
    if let Some(value) = crate::json::field(body, "truncate_prompt_tokens") {
        if crate::json::field(body, "max_length").is_some() {
            return Err(Refused::request(
                "max_length and truncate_prompt_tokens cannot both be set",
            ));
        }
        let ok = value.as_u64().is_some_and(|u| u > 0)
            || value.as_i64().is_some_and(|i| i > 0);
        if !ok {
            return Err(Refused::request(
                "truncate_prompt_tokens must be a positive integer",
            ));
        }
        out.insert("max_length".into(), value.clone());
    }
    Ok(Value::Object(out))
}

fn strings<'a>(body: &'a Value, key: &str) -> Result<Vec<&'a Value>, Refused> {
    let value = body
        .get(key)
        .ok_or_else(|| Refused::request(format!("{key} is required")))?;
    if value.is_string() {
        non_empty_string(value, key)?;
        return Ok(vec![value]);
    }
    let Some(items) = value.as_array() else {
        return Err(Refused::request(format!(
            "{key} must be a string or non-empty list"
        )));
    };
    if items.is_empty() {
        return Err(Refused::request(format!(
            "{key} must be a string or non-empty list"
        )));
    }
    for v in items {
        non_empty_string(v, key)?;
    }
    Ok(items.iter().collect())
}

fn logit_difference(meta: &Value) -> Result<f64, Refused> {
    let yes = meta.get("logit_yes").and_then(Value::as_f64).unwrap_or(0.0);
    let no = meta.get("logit_no").and_then(Value::as_f64).unwrap_or(0.0);
    let difference = yes - no;
    if !difference.is_finite() {
        return Err(Refused::server("rerank inference failed"));
    }
    Ok(difference)
}

fn score_item(index: usize, score: Value) -> Value {
    json!({
        "index": index,
        "object": "score",
        "score": score,
    })
}

/// vLLM's pair scores: one query's documents as one rerank request, else
/// one a pair, every pair checked first (upstream `score_routes.zig:187 scores`).
fn scores(state: &AppState, body: &Value) -> Result<Value, Refused> {
    for key in ["top_n", "return_documents", "return_text", "raw_scores"] {
        if crate::json::has(body, key) {
            return Err(Refused::request(format!(
                "{key} is only supported by rerank requests"
            )));
        }
    }
    let left = strings(body, "text_1")?;
    let right = strings(body, "text_2")?;
    if left.len() != right.len() && left.len() != 1 && right.len() != 1 {
        return Err(Refused::request(
            "text_1 and text_2 lists must have equal lengths or one item to broadcast",
        ));
    }
    let n = left.len().max(right.len());
    let truncate = crate::json::field(body, "truncate_prompt_tokens").is_some();
    let mut data: Vec<Value> = vec![Value::Null; n];
    let mut tokens: i64 = 0;
    if left.len() == 1 {
        let documents = Value::Array(right.iter().map(|&v| v.clone()).collect());
        let normalized = request(body, left[0], &documents, false)?;
        crate::rerank_route::validate(state, &normalized, truncate)?;
        let scored = crate::rerank_route::reply(state, &normalized, truncate)?;
        tokens = scored
            .get("usage")
            .and_then(|u| u.get("total_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        if let Some(rows) = scored.get("results").and_then(Value::as_array) {
            for row in rows {
                let i = row.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                if i < n {
                    data[i] = score_item(
                        i,
                        row.get("relevance_score").cloned().unwrap_or(Value::Null),
                    );
                }
            }
        }
    } else {
        let mut asks: Vec<(Value, Value)> = Vec::with_capacity(n);
        for i in 0..n {
            let doc = if right.len() == 1 { right[0] } else { right[i] };
            let normalized = request(body, left[i], &Value::Array(vec![doc.clone()]), false)?;
            crate::rerank_route::validate(state, &normalized, truncate)?;
            asks.push((normalized, doc.clone()));
        }
        for (i, (ask, _)) in asks.iter().enumerate() {
            let scored = crate::rerank_route::reply(state, ask, truncate)?;
            tokens += scored
                .get("usage")
                .and_then(|u| u.get("total_tokens"))
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let score = scored
                .get("results")
                .and_then(Value::as_array)
                .and_then(|r| r.first())
                .and_then(|row| row.get("relevance_score"))
                .cloned()
                .unwrap_or(Value::Null);
            data[i] = score_item(i, score);
        }
    }
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    Ok(json!({
        "id": format!("score-{}", state.next_request_id()),
        "object": "list",
        "created": created,
        "model": state.config.served_name,
        "data": data,
        "usage": {
            "prompt_tokens": tokens,
            "completion_tokens": 0,
            "total_tokens": tokens,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rerank_route;
    use crate::state::AppState;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use std::sync::Mutex;
    use tensorfold_engine::engine::{Info, Memory, Status};
    use tensorfold_engine::{DecideError, EventSink, Rerank, ScoreError};

    struct FakeRerank {
        seen: Mutex<Vec<Vec<u32>>>,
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
            logits[0] = prompt.len() as f64;
            logits[1] = 0.0;
            Ok(0.0)
        }
        fn decide(&self, _d: &mut tensorfold_engine::Decision<'_>) -> Result<(), DecideError> {
            Err(DecideError::Unsupported)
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
        inner.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
        ));
        inner.with_decoder(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, true),
        ));
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    fn state() -> Arc<AppState> {
        let tokenizer = byte_tokenizer();
        let dir = std::env::temp_dir().join(format!(
            "tf-score-routes-{}-{}",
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
            "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}<|end|>",
        )
        .unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let engine = Arc::new(FakeRerank {
            seen: Mutex::new(Vec::new()),
        });
        Arc::new(AppState::new(crate::Config::new("m".into())).with_engine(engine, text))
    }

    use tower::util::ServiceExt;

    async fn ask(path: &str, body: &str) -> (StatusCode, Value) {
        let app = crate::routes::router(state());
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri(path)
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

    /// Mirrors `score_routes_test.zig` "pair scores keep request order,
    /// broadcast both sides and report usage".
    #[tokio::test]
    async fn score_shapes_pair_scores_keep_request_order_broadcast_both_sides_and_report_usage() {
        let (status, out) = ask(
            "/score",
            r#"{"model":"m","text_1":"q","text_2":["low","high","mid"]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(out["object"], "list");
        assert_eq!(out["model"], "m");
        assert!(out["created"].as_i64().unwrap() > 0);
        assert!(out["usage"]["total_tokens"].as_i64().unwrap() > 0);
        assert_eq!(out["usage"]["completion_tokens"], 0);
        let rows = out["data"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row["index"], i);
            assert_eq!(row["object"], "score");
        }
        let paired = ask(
            "/v1/score",
            r#"{"text_1":["q1","q2"],"text_2":["high","low"]}"#,
        )
        .await;
        assert_eq!(paired.0, StatusCode::OK);
        assert_eq!(paired.1["data"].as_array().unwrap().len(), 2);
        let broadcast = ask("/score", r#"{"text_1":["q1","q2"],"text_2":"mid"}"#).await;
        assert_eq!(broadcast.1["data"].as_array().unwrap().len(), 2);
    }

    /// Mirrors `score_routes_test.zig` "TEI ranks stably, applies top_n and
    /// returns text only when requested".
    #[tokio::test]
    async fn score_shapes_tei_ranks_stably_applies_top_n_and_returns_text_only_when_requested() {
        let (status, out) = ask(
            "/rerank",
            r#"{"query":"q","texts":["mid","high","tie","low"],"top_n":3,"return_text":true}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let rows = out.as_array().unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0]["text"], "high");
        assert!(rows[0].get("relevance_score").is_none());
        let plain = ask("/v1/rerank", r#"{"query":"q","texts":["low","high"],"top_n":9}"#).await;
        assert_eq!(plain.1.as_array().unwrap().len(), 2);
        assert!(plain.1[0].get("text").is_none());
        let alias = ask(
            "/rerank",
            r#"{"query":"q","texts":["high"],"return_documents":true}"#,
        )
        .await;
        assert_eq!(alias.1[0]["text"], "high");
        let past = ask(
            "/rerank",
            r#"{"query":"q","texts":["low","high"],"top_n":92233720368547758080}"#,
        )
        .await;
        assert_eq!(past.1.as_array().unwrap().len(), 2);
        let nulls = ask(
            "/rerank",
            r#"{"query":"q","texts":["high"],"truncate":null,"truncation_direction":null,"return_text":null}"#,
        )
        .await;
        assert!(nulls.1[0].get("text").is_none());
    }

    /// Mirrors `score_routes_test.zig` "Cohere wraps string documents and
    /// preserves supplied document objects".
    #[tokio::test]
    async fn score_shapes_cohere_wraps_string_documents_and_preserves_supplied_objects() {
        let (status, out) = ask(
            "/v2/rerank",
            r#"{"query":"q","documents":["low",{"text":"high","title":"kept"},"mid"],"top_n":2,"return_documents":true}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let rows = out["results"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["document"]["title"], "kept");
        assert!(out["id"].as_str().unwrap().starts_with("rerank-"));
        assert_eq!(out["meta"]["api_version"]["version"], "2");
        let omitted = ask("/v2/rerank", r#"{"query":"q","documents":["high"]}"#).await;
        assert!(omitted.1["results"][0].get("document").is_none());
    }

    /// Mirrors `score_routes_test.zig` "malformed fields and all score-pair
    /// bounds refuse before inference".
    #[tokio::test]
    async fn score_shapes_malformed_fields_and_pair_bounds_refuse_before_inference() {
        let cases = [
            ("/score", r#"{"text_1":["q","r"],"text_2":["low","mid","high"]}"#, "equal lengths"),
            ("/score", r#"{"text_1":"q","text_2":["low",3]}"#, "text_2"),
            ("/score", r#"{"text_1":"q","text_2":"high","top_n":1}"#, "top_n"),
            ("/score", r#"{"model":"other","text_1":"q","text_2":"high"}"#, "not served"),
            ("/rerank", r#"{"query":"q","texts":[]}"#, "texts"),
            ("/rerank", r#"{"query":"q","texts":["high"],"top_n":0}"#, "top_n"),
            ("/rerank", r#"{"query":"q","texts":["high"],"return_text":1}"#, "return_text"),
            ("/rerank", r#"{"query":"q","texts":["high"],"truncation_direction":"Left"}"#, "Right"),
            ("/v2/rerank", r#"{"query":"q","documents":[{}]}"#, "text"),
            ("/v2/rerank", r#"{"query":"q","documents":["high"],"return_documents":"yes"}"#, "return_documents"),
            ("/v2/rerank", r#"{"query":"q","documents":["high"],"max_tokens_per_doc":32}"#, "max_tokens_per_doc"),
        ];
        for (path, body, says) in cases {
            let raw: Value = serde_json::from_str(body).unwrap();
            let err = reply(&state(), path, &raw).expect_err("refused");
            assert_eq!(err.status(), 400, "{path} {body}: {err:?}");
            assert!(err.message.contains(says), "{path} {body}: {}", err.message);
        }
    }

    /// Mirrors `score_routes_test.zig` "TEI truncation is explicit and legacy
    /// responses stay byte-identical".
    #[tokio::test]
    async fn score_shapes_tei_truncation_is_explicit_and_legacy_responses_stay_identical() {
        let st = state();
        let body: Value = serde_json::from_str(r#"{"query":"q","documents":["low","high"]}"#).unwrap();
        let old = rerank_route::reply(&st, &body, true).unwrap();
        let translated = reply(&st, "/v1/rerank", &body).unwrap();
        assert_eq!(rerank::encode(&old), rerank::encode(&translated));
        let long = "x".repeat(100);
        let raw: Value =
            serde_json::from_str(&format!(r#"{{"query":"q","texts":["{long}"],"max_length":40}}"#))
                .unwrap();
        let err = reply(&st, "/rerank", &raw).err().unwrap();
        assert!(err.message.contains("truncation is disabled"), "{}", err.message);
        let permitted: Value = serde_json::from_str(&format!(
            r#"{{"query":"q","texts":["{long}"],"max_length":40,"truncate":true}}"#
        ))
        .unwrap();
        assert_eq!(
            reply(&st, "/rerank", &permitted)
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            1
        );
    }

    /// Mirrors `score_routes_test.zig` "dispatcher and key scopes include all
    /// aliases and keep PUT limited".
    #[tokio::test]
    async fn score_shapes_dispatcher_and_scopes_include_all_aliases_and_keep_put_limited() {
        for (path, body) in [
            ("/score", r#"{"text_1":"q","text_2":"high"}"#),
            ("/v1/score", r#"{"text_1":"q","text_2":"high"}"#),
            ("/rerank", r#"{"query":"q","texts":["high"]}"#),
            ("/v2/rerank", r#"{"query":"q","documents":["high"]}"#),
        ] {
            let (status, _) = ask(path, body).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            let infer = crate::auth_scope::Scopes {
                inference: true,
                ..Default::default()
            };
            let read = crate::auth_scope::Scopes {
                read: true,
                ..Default::default()
            };
            assert!(crate::auth_scope::allows(infer, "POST", path));
            assert!(!crate::auth_scope::allows(read, "POST", path));
        }
    }
}
