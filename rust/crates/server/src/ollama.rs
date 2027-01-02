//! Ollama's HTTP API on the native server: chat, generate, embeddings and
//! discovery, translated onto the OpenAI seam.
//!
//! Port of `zig/src/server/ollama.zig` (413 lines, 6 translation tests) plus
//! the NDJSON wire shaping (`Wire`). The live embedding/readout result seams
//! remain unported (engine's embedding payload is opaque); their response
//! shapes and legacy request translation are carried here.

use crate::errors::{self, Refused};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use serde_json::{json, Map, Value};
use std::sync::Arc;

const MAPPED: [&str; 8] = [
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
];

/// Translate Ollama's `options` and `think` onto the chat request the engine
/// already reads.
///
/// Upstream: `ollama.zig:15  pub fn options`.
pub fn options(window: u32, raw: &Value, out: &mut Map<String, Value>) -> Result<(), Refused> {
    if let Some(opts) = raw.get("options").filter(|v| !v.is_null()) {
        let Some(obj) = opts.as_object() else {
            return Err(Refused::request("options must be an object"));
        };
        for (key, v) in obj {
            if key == "num_ctx" {
                if let Some(n) = int_value(v) {
                    if n > i64::from(window) {
                        return Err(Refused::request(
                            "num_ctx is above this model's context window",
                        ));
                    }
                } else if v.is_number()
                    && v.as_f64().is_some_and(|f| f > f64::from(window))
                {
                    return Err(Refused::request(
                        "num_ctx is above this model's context window",
                    ));
                }
                continue;
            }
            if key != "num_predict" && !MAPPED.contains(&key.as_str()) {
                return Err(Refused::request(format!(
                    "option {key} is not supported by this engine"
                )));
            }
        }
        for key in MAPPED {
            if let Some(v) = obj.get(key) {
                out.insert(key.to_string(), v.clone());
            }
        }
        if let Some(v) = obj.get("num_predict") {
            out.insert("max_tokens".into(), v.clone());
        }
    }
    if let Some(think) = raw.get("think").filter(|v| !v.is_null()) {
        let Some(on) = think.as_bool() else {
            return Err(Refused::request("think must be a boolean"));
        };
        out.insert(
            "chat_template_kwargs".into(),
            json!({"enable_thinking": on}),
        );
    }
    Ok(())
}

fn int_value(v: &Value) -> Option<i64> {
    if let Some(i) = v.as_i64() {
        return Some(i);
    }
    if let Some(u) = v.as_u64() {
        return i64::try_from(u).ok();
    }
    v.as_str().and_then(|s| s.parse::<i64>().ok())
}

/// `/api/chat` and `/api/generate` body as a chat request with
/// `return_token_ids` on.
///
/// Upstream: `ollama.zig:44  pub fn chatBody`.
pub fn chat_body(model: &str, window: u32, raw: &Value) -> Result<Value, Refused> {
    let Some(obj) = raw.as_object() else {
        return Err(Refused::request("request body must be an object"));
    };
    if raw
        .get("execution_witness")
        .is_some_and(crate::pyrepr::truthy)
    {
        return Err(Refused::request(
            "execution_witness is supported on /v1/chat/completions and /v1/completions only",
        ));
    }
    let mut out = Map::new();
    out.insert("model".into(), json!(model));
    if let Some(messages) = obj.get("messages") {
        if !messages.is_array() {
            return Err(Refused::request("messages must be an array"));
        }
        out.insert("messages".into(), messages.clone());
    } else if let Some(prompt) = obj.get("prompt") {
        let Some(prompt) = prompt.as_str() else {
            return Err(Refused::request("prompt must be a string"));
        };
        out.insert(
            "messages".into(),
            json!([{"role": "user", "content": prompt}]),
        );
    } else {
        return Err(Refused::request(
            "a chat request needs messages; a generate request needs a prompt",
        ));
    }
    if let Some(system) = obj.get("system") {
        let Some(system) = system.as_str() else {
            return Err(Refused::request("system must be a string"));
        };
        let mut list = vec![json!({"role": "system", "content": system})];
        if let Some(messages) = out.get("messages").and_then(Value::as_array) {
            list.extend(messages.iter().cloned());
        }
        out.insert("messages".into(), Value::Array(list));
    }
    if let Some(format) = obj.get("format") {
        match format {
            Value::String(name) => {
                if name != "json" {
                    return Err(Refused::request(
                        "format must be \"json\" or a JSON schema object",
                    ));
                }
                out.insert(
                    "response_format".into(),
                    json!({"type": "json_object"}),
                );
            }
            Value::Object(_) => {
                out.insert(
                    "response_format".into(),
                    json!({"type": "json_schema", "json_schema": {"schema": format}}),
                );
            }
            _ => {
                return Err(Refused::request(
                    "format must be \"json\" or a JSON schema object",
                ));
            }
        }
    }
    if let Some(tools) = obj.get("tools") {
        if !tools.is_array() {
            return Err(Refused::request("tools must be an array"));
        }
        out.insert("tools".into(), tools.clone());
        if let Some(choice) = obj.get("tool_choice") {
            out.insert("tool_choice".into(), choice.clone());
        }
    } else if obj.get("tool_choice").is_some() {
        return Err(Refused::request("tool_choice needs tools"));
    }
    if obj.get("images").is_some() {
        return Err(Refused::request("images are not supported by this engine"));
    }
    if let Some(stream) = obj.get("stream") {
        if !stream.is_boolean() {
            return Err(Refused::request(
                "stream must be true, false or absent",
            ));
        }
        out.insert("stream".into(), stream.clone());
    }
    out.insert("return_token_ids".into(), json!(true));
    options(window, raw, &mut out)?;
    Ok(Value::Object(out))
}

/// Translates legacy Ollama `/api/embeddings` (`prompt` -> `input`), refusing
/// unknown fields by name.
///
/// Upstream: `ollama.zig:369  pub fn legacyEmbedBody`.
pub fn legacy_embed_body(raw: &Value) -> Result<Value, Refused> {
    let Some(obj) = raw.as_object() else {
        return Err(Refused::request("request body must be an object"));
    };
    for key in obj.keys() {
        if key != "model" && key != "prompt" {
            return Err(Refused::request(format!(
                "field {key} is not supported by this engine"
            )));
        }
    }
    let Some(prompt) = obj.get("prompt") else {
        return Err(Refused::request(
            "prompt is required for /api/embeddings",
        ));
    };
    if !prompt.is_string() {
        return Err(Refused::request("prompt must be a string"));
    }
    let mut out = Map::new();
    if let Some(model) = obj.get("model") {
        if !model.is_string() {
            return Err(Refused::request("model must be a string"));
        }
        out.insert("model".into(), model.clone());
    }
    out.insert("input".into(), prompt.clone());
    Ok(Value::Object(out))
}

/// RFC 3339 UTC time from Unix seconds, as Ollama's `created_at` field.
///
/// Upstream: `ollama.zig:293  fn rfc3339`.
pub fn rfc3339(secs: i64) -> String {
    let secs = secs.max(0);
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Days since 1970-01-01 to (year, month, day), Howard Hinnant's algorithm.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

/// A duration's seconds as nanoseconds (Ollama's `*_duration` fields).
///
/// Upstream: `ollama.zig:306  fn duration`.
pub fn duration(seconds: &Value) -> i64 {
    let value = match seconds {
        Value::Number(n) => n.as_f64().unwrap_or(0.0),
        Value::String(s) => s.parse::<f64>().unwrap_or(0.0),
        _ => 0.0,
    };
    (value.max(0.0) * 1e9) as i64
}

/// The NDJSON error line: `{"error": "..."}`, under confidential output the
/// fixed words for its status.
///
/// Upstream: `ollama.zig:151  Wire.event`'s error branch.
pub fn error_line(payload: &Value) -> Value {
    let error = payload.get("error");
    let message = match error {
        Some(Value::Object(e)) => e
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("the request failed"),
        Some(Value::String(s)) => s.as_str(),
        _ => "the request failed",
    };
    let shown = if crate::confidential_output::active() {
        crate::confidential_output::line_message(None, error)
    } else {
        message.to_string()
    };
    json!({"error": shown})
}

/// One NDJSON line of streamed content.
///
/// Upstream: `ollama.zig:172  Wire.event`'s success branch.
pub fn delta_line(
    model: &str,
    created: i64,
    generate: bool,
    text: &str,
) -> Value {
    let content = if generate {
        json!({"response": text})
    } else {
        json!({"message": {"role": "assistant", "content": text}})
    };
    let mut o = Map::new();
    o.insert("model".into(), json!(model));
    o.insert("created_at".into(), json!(rfc3339(created)));
    if let Value::Object(map) = content {
        for (k, v) in map {
            o.insert(k, v);
        }
    }
    o.insert("done".into(), json!(false));
    Value::Object(o)
}

/// The final `done: true` NDJSON line, with the runtime's durations, token
/// count and prompt count.
///
/// Upstream: `ollama.zig:229  Wire.doneLine`.
pub fn done_line(
    model: &str,
    created: i64,
    generate: bool,
    streaming: bool,
    generated: &str,
    last: Option<&Value>,
) -> Value {
    let mut o = Map::new();
    o.insert("model".into(), json!(model));
    o.insert("created_at".into(), json!(rfc3339(created)));
    if generate {
        o.insert("response".into(), json!(generated));
    } else {
        o.insert(
            "message".into(),
            json!({"role": "assistant", "content": generated}),
        );
    }
    let _ = streaming;
    if let Some(value) = last {
        if let Some(t) = value.get("tensorfold").and_then(Value::as_object) {
            if let Some(v) = t.get("prefill_seconds") {
                o.insert("prompt_eval_duration".into(), json!(duration(v)));
            }
            if let Some(v) = t.get("seconds") {
                o.insert("eval_duration".into(), json!(duration(v)));
            }
            if let Some(Value::Array(ids)) = t.get("token_ids") {
                o.insert("eval_count".into(), json!(ids.len() as i64));
                o.insert("token_ids".into(), Value::Array(ids.clone()));
            }
        }
        if let Some(u) = value.get("usage").and_then(Value::as_object) {
            if let Some(v) = u.get("prompt_tokens") {
                o.insert("prompt_eval_count".into(), v.clone());
            }
        }
        if let Some(reason) = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(|c| c.get("finish_reason"))
            .filter(|v| v.is_string())
        {
            o.insert("done_reason".into(), reason.clone());
        }
    }
    if !o.contains_key("done_reason") {
        o.insert("done_reason".into(), json!("stop"));
    }
    o.insert("done".into(), json!(true));
    Value::Object(o)
}

/// The `/api/embed` response shape: `embeddings` from each row's
/// `embedding`, and `prompt_eval_count` when usage carries `prompt_tokens`.
///
/// Upstream: `ollama.zig:312  pub fn embed`.
pub fn embed_response(model: &str, value: &Value) -> Value {
    let rows: Vec<Value> = value
        .get("data")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .map(|item| {
                    item.get("embedding")
                        .cloned()
                        .unwrap_or_else(|| json!([]))
                })
                .collect()
        })
        .unwrap_or_default();
    let mut out = Map::new();
    out.insert("model".into(), json!(model));
    out.insert("embeddings".into(), Value::Array(rows));
    if let Some(v) = value
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
    {
        out.insert("prompt_eval_count".into(), v.clone());
    }
    Value::Object(out)
}

/// The legacy `/api/embeddings` response shape: the first row's vector under
/// `embedding`.
///
/// Upstream: `ollama.zig:393  pub fn embeddingsLegacy`.
pub fn legacy_embed_response(value: &Value) -> Value {
    let vec = value
        .get("data")
        .and_then(Value::as_array)
        .and_then(|rows| rows.first())
        .and_then(|row| row.get("embedding"))
        .cloned()
        .unwrap_or_else(|| json!([]));
    json!({"embedding": vec})
}

// ---- HTTP handlers over the axum server ----

fn windows(state: &crate::AppState) -> u32 {
    state
        .engine_info
        .as_ref()
        .map(|i| i.context_window)
        .unwrap_or(0)
}

fn openai_error_response(refused: &Refused, param: &str) -> axum::response::Response {
    let code = StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
    (
        code,
        crate::json_write::PythonJson(errors::wrap_error(errors::error_body(refused, param))),
    )
        .into_response()
}

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn ndjson(lines: &[Value]) -> axum::response::Response {
    let mut body = String::new();
    for line in lines {
        body.push_str(&crate::json_write::dumps_with(
            line,
            &crate::json_write::Options {
                ascii: false,
                compact: true,
            },
        ));
        body.push('\n');
    }
    (
        StatusCode::OK,
        [
            ("content-type", "application/x-ndjson"),
            ("connection", "close"),
        ],
        body,
    )
        .into_response()
}

async fn chat_or_generate(
    state: &Arc<crate::AppState>,
    headers: &HeaderMap,
    body: &axum::body::Bytes,
    generate: bool,
) -> axum::response::Response {
    let key_digest = state.auth.key_digest(headers);
    let gate = crate::request_gate::enter(
        state,
        key_digest,
        crate::load_ledger::RouteGroup::ChatCompletions,
        crate::request_gate::RouteKind::TEXT,
    );
    if let Some(refusal) = gate.refusal.clone() {
        return crate::request_gate::refuse_response(refusal, false);
    }
    let _gate_held = gate.held;
    if state.engine.is_none() || state.text.is_none() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            crate::json_write::PythonJson(json!({
                "error": {"message": state.engineless_problem, "type": "engine_unavailable"}
            })),
        )
            .into_response();
    }
    let raw: Value = match crate::json_parse::parse(body) {
        Ok(v) => v,
        Err(message) => {
            return openai_error_response(&Refused::request(message), "messages");
        }
    };
    let translated = match chat_body(&state.config.served_name, windows(state), &raw) {
        Ok(v) => v,
        Err(refused) => return openai_error_response(&refused, "messages"),
    };
    let streaming = raw
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let created = now_secs();
    let model = state.config.served_name.clone();
    let trace_id = crate::ids::make("chatcmpl-", 32);
    let key_label = state.auth.match_headers(headers).unwrap_or_default();
    let (mut trace, quarantined) =
        crate::request_trace::begin_request(&state.config, &trace_id, &translated, true, &key_label);
    if quarantined {
        let (status, body) = trace.refuse(&trace_id);
        trace.finish();
        return (
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
            crate::json_write::PythonJson(body),
        )
            .into_response();
    }
    let plan = match tokio::task::block_in_place(|| {
        crate::openai_plan::plan(state, true, &translated, None, false, Some(&trace_id))
    }) {
        Ok(plan) => plan,
        Err(refused) => {
            let wrapped = errors::wrap_error(errors::error_body(&refused, "messages"));
            trace.reply(refused.status(), &wrapped);
            trace.finish();
            if streaming {
                let line = error_line(&wrapped);
                return ndjson(&[line]);
            }
            return openai_error_response(&refused, "messages");
        }
    };
    let reply = match tokio::task::block_in_place(|| {
        crate::chat::generate_planned_cancel(state, &translated, &plan, None, key_digest)
    }) {
        Ok(reply) => reply,
        Err(refused) => {
            let wrapped = errors::wrap_error(errors::error_body(&refused, "messages"));
            trace.reply(refused.status(), &wrapped);
            trace.finish();
            if streaming {
                let line = error_line(&wrapped);
                return ndjson(&[line]);
            }
            return openai_error_response(&refused, "messages");
        }
    };
    let content = reply.content.clone();
    let mut trace_reply = json!({
        "id": trace_id,
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": reply.finish_reason,
        }],
        "usage": {
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "cached_tokens": reply.cached_tokens,
        },
        "tensorfold": reply.runtime,
    });
    if streaming {
        trace.open();
        if let Some(choice) = trace_reply
            .get_mut("choices")
            .and_then(Value::as_array_mut)
            .and_then(|c| c.first_mut())
            .and_then(Value::as_object_mut)
        {
            let content = choice.remove("message");
            if let Some(content) = content {
                choice.insert("delta".into(), content);
            }
        }
        trace.event(Some(&trace_reply));
        trace.event(None);
    } else {
        trace.reply(StatusCode::OK.as_u16(), &trace_reply);
    }
    trace.finish();
    let token_ids = reply
        .runtime
        .get("token_ids")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let last = json!({
        "tensorfold": reply.runtime,
        "usage": {"prompt_tokens": reply.prompt_tokens},
        "choices": [{"finish_reason": reply.finish_reason}],
    });
    if streaming {
        let mut lines = Vec::new();
        for ch in content.chars() {
            lines.push(delta_line(
                &model,
                created,
                generate,
                &ch.to_string(),
            ));
        }
        let done = done_line(&model, created, generate, true, "", Some(&last));
        lines.push(done);
        return ndjson(&lines);
    }
    let line = done_line(
        &model,
        created,
        generate,
        false,
        &content,
        Some(&last),
    );
    let _ = token_ids;
    ndjson(&[line])
}

/// POST /api/chat.
pub async fn chat(
    State(state): State<Arc<crate::AppState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> axum::response::Response {
    chat_or_generate(&state, &headers, &body, false).await
}

/// POST /api/generate.
pub async fn generate(
    State(state): State<Arc<crate::AppState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> axum::response::Response {
    chat_or_generate(&state, &headers, &body, true).await
}

/// GET /api/tags: served names and aliases with no fabricated fields.
pub async fn tags(State(state): State<Arc<crate::AppState>>) -> axum::response::Response {
    let models: Vec<Value> = state
        .config
        .model_ids
        .iter()
        .map(|id| json!({"name": id, "model": id}))
        .collect();
    (
        StatusCode::OK,
        crate::json_write::PythonJson(json!({"models": models})),
    )
        .into_response()
}

/// GET/POST /api/show.
pub async fn show(State(state): State<Arc<crate::AppState>>) -> axum::response::Response {
    let template = state
        .text
        .as_ref()
        .map(|t| t.template.source().to_string())
        .unwrap_or_default();
    (
        StatusCode::OK,
        crate::json_write::PythonJson(json!({
            "modelfile": "",
            "parameters": "",
            "template": template,
            "details": {},
        })),
    )
        .into_response()
}

/// GET /api/ps.
pub async fn ps(State(state): State<Arc<crate::AppState>>) -> axum::response::Response {
    let name = &state.config.served_name;
    (
        StatusCode::OK,
        crate::json_write::PythonJson(json!({
            "models": [{"name": name, "model": name}]
        })),
    )
        .into_response()
}

/// GET /api/version.
pub async fn version(State(state): State<Arc<crate::AppState>>) -> axum::response::Response {
    (
        StatusCode::OK,
        crate::json_write::PythonJson(json!({
            "version": state.config.identity_version
        })),
    )
        .into_response()
}

fn ollama_error(conn_text: &str, status: StatusCode) -> axum::response::Response {
    let shown = if crate::confidential_output::active() {
        crate::confidential_output::line_message(Some(status.as_u16()), None)
    } else {
        conn_text.to_string()
    };
    (
        status,
        crate::json_write::PythonJson(json!({"error": shown})),
    )
        .into_response()
}

/// POST /api/embed: live embedding payloads are not ported yet (the engine's
/// embedding batch is an opaque seam), so this answers 501 with the reason.
pub async fn embed(
    State(state): State<Arc<crate::AppState>>,
    body: axum::body::Bytes,
) -> axum::response::Response {
    let raw = match crate::json_parse::parse(&body) {
        Ok(v) => v,
        Err(message) => return ollama_error(&message, StatusCode::BAD_REQUEST),
    };
    if raw.get("input").is_none() {
        return ollama_error("input is required for /api/embed", StatusCode::BAD_REQUEST);
    }
    if state
        .engine_info
        .as_ref()
        .is_none_or(|i| i.embeddings.is_none())
    {
        return ollama_error(
            "this model produces no embeddings",
            StatusCode::BAD_REQUEST,
        );
    }
    ollama_error(
        "embeddings are not supported by this engine build yet",
        StatusCode::NOT_IMPLEMENTED,
    )
}

/// POST /api/embeddings (legacy): translates `prompt` to `input` first, then
/// the same 501 as `/api/embed` (or the Ollama-shaped validation refusal).
pub async fn embeddings_legacy(
    State(state): State<Arc<crate::AppState>>,
    body: axum::body::Bytes,
) -> axum::response::Response {
    let raw = match crate::json_parse::parse(&body) {
        Ok(v) => v,
        Err(message) => return ollama_error(&message, StatusCode::BAD_REQUEST),
    };
    if let Err(refused) = legacy_embed_body(&raw) {
        return ollama_error(&refused.message, StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST));
    }
    if state
        .engine_info
        .as_ref()
        .is_none_or(|i| i.embeddings.is_none())
    {
        return ollama_error(
            "this model produces no embeddings",
            StatusCode::BAD_REQUEST,
        );
    }
    ollama_error(
        "embeddings are not supported by this engine build yet",
        StatusCode::NOT_IMPLEMENTED,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body_text(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }

    /// Upstream: `ollama_test.zig:12  test "ollama options map onto the chat request and think becomes a template kwarg"`.
    #[test]
    fn ollama_options_map_onto_the_chat_request_and_think_becomes_a_template_kwarg() {
        let raw = body_text(
            r#"{"model":"m","messages":[{"role":"user","content":"H"}],"think":true,"options":{"temperature":0.3,"top_k":20,"top_p":0.9,"min_p":0.1,"num_predict":7,"seed":4,"presence_penalty":0.2,"frequency_penalty":0.3}}"#,
        );
        let chat = chat_body("local-model", 4096, &raw).unwrap();
        assert_eq!(chat["model"], json!("local-model"));
        assert_eq!(chat["return_token_ids"], json!(true));
        assert_eq!(chat["temperature"], json!(0.3));
        assert_eq!(chat["max_tokens"], json!(7));
        assert_eq!(chat["chat_template_kwargs"]["enable_thinking"], json!(true));
    }

    /// Upstream: `ollama_test.zig:33  test "ollama refuses unsupported options by name and a num_ctx past the window"`.
    #[test]
    fn ollama_refuses_unsupported_options_by_name_and_a_num_ctx_past_the_window() {
        for option in ["mirostat", "repeat_penalty", "tfs_z", "num_ctx"] {
            let value = if option == "num_ctx" { "8192" } else { "1" };
            let raw = body_text(&format!(
                "{{\"prompt\":\"H\",\"options\":{{\"{option}\":{value}}}}}"
            ));
            let err = chat_body("local-model", 4096, &raw).unwrap_err();
            if option == "num_ctx" {
                assert!(err.message.contains("context window"), "{}", err.message);
            } else {
                assert!(err.message.contains(option), "{}", err.message);
            }
        }
    }

    /// Upstream: `ollama_test.zig:48  test "ollama generate prompt and system become chat messages"`.
    #[test]
    fn ollama_generate_prompt_and_system_become_chat_messages() {
        let raw = body_text("{\"prompt\":\"H\",\"system\":\"rules\"}");
        let chat = chat_body("local-model", 4096, &raw).unwrap();
        let messages = chat["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], json!("system"));
        assert_eq!(messages[0]["content"], json!("rules"));
        assert_eq!(messages[1]["role"], json!("user"));
        assert_eq!(messages[1]["content"], json!("H"));
    }

    /// Upstream: `ollama_test.zig:64  test "ollama stops and seed pass through unchanged"`.
    #[test]
    fn ollama_stops_and_seed_pass_through_unchanged() {
        let raw =
            body_text("{\"prompt\":\"H\",\"options\":{\"stop\":[\"END\"],\"seed\":9,\"top_k\":40}}");
        let chat = chat_body("local-model", 4096, &raw).unwrap();
        assert_eq!(chat["stop"].as_array().unwrap().len(), 1);
        assert_eq!(chat["seed"], json!(9));
        assert_eq!(chat["top_k"], json!(40));
    }

    /// Upstream: `ollama_test.zig:74  test "ollama maps json format and tools, and refuses unknown fields by name"`.
    #[test]
    fn ollama_maps_json_format_and_tools_and_refuses_unknown_fields_by_name() {
        let mapped = body_text(
            r#"{"prompt":"H","format":"json","tools":[{"type":"function","function":{"name":"lookup"}}],"tool_choice":"auto","stream":false}"#,
        );
        let chat = chat_body("local-model", 4096, &mapped).unwrap();
        assert_eq!(chat["response_format"]["type"], json!("json_object"));
        assert_eq!(chat["tools"].as_array().unwrap().len(), 1);
        assert_eq!(chat["stream"], json!(false));
        for (field, value) in [
            ("format", "\"xml\""),
            ("tools", "{}"),
            ("images", "[]"),
            ("stream", "\"yes\""),
        ] {
            let raw = body_text(&format!("{{\"prompt\":\"H\",\"{field}\":{value}}}"));
            let err = chat_body("local-model", 4096, &raw).unwrap_err();
            assert!(err.message.contains(field), "{}", err.message);
        }
    }

    /// Upstream: `ollama_test.zig:91  test "ollama legacy /api/embeddings translates prompt and refuses unknown fields by name"`.
    #[test]
    fn ollama_legacy_embeddings_translates_prompt_and_refuses_unknown_fields_by_name() {
        let mapped =
            legacy_embed_body(&body_text("{\"model\":\"bge-m3\",\"prompt\":\"hello\"}")).unwrap();
        assert_eq!(mapped["input"], json!("hello"));
        assert_eq!(mapped["model"], json!("bge-m3"));
        assert!(legacy_embed_body(&body_text("{\"model\":\"bge-m3\"}")).is_err());
        assert!(legacy_embed_body(&body_text("{\"prompt\":123}")).is_err());
        assert!(legacy_embed_body(&body_text("{\"model\":123,\"prompt\":\"hi\"}")).is_err());
        for field in ["options", "keep_alive", "truncate"] {
            let raw = body_text(&format!("{{\"prompt\":\"hi\",\"{field}\":1}}"));
            let err = legacy_embed_body(&raw).unwrap_err();
            assert!(err.message.contains(field), "{}", err.message);
        }
    }

    /// Upstream: `ollama_e2e_test.zig`'s shape checks, without a live socket:
    /// `created_at` is a 20-character RFC 3339 UTC timestamp and durations
    /// are nanoseconds.
    #[test]
    fn ollama_created_at_and_durations_match_ollama_shapes() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(duration(&json!(1.5)), 1_500_000_000);
        assert_eq!(duration(&json!("0.25")), 250_000_000);
        assert_eq!(duration(&json!(-1)), 0);
    }

    fn test_byte_tokenizer() -> tensorfold_core::Tokenizer {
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
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    fn test_temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-ollama-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}\n{% endfor %}",
        )
        .unwrap();
        dir
    }

    struct TestEngine {
        tokens: Vec<u32>,
    }

    impl tensorfold_engine::Engine for TestEngine {
        fn info(&self) -> tensorfold_engine::engine::Info {
            tensorfold_engine::engine::Info {
                context_window: 4096,
                name: "fake-model".into(),
                ..tensorfold_engine::engine::Info::default()
            }
        }
        fn submit(
            &self,
            id: tensorfold_engine::Id,
            _request: Box<tensorfold_engine::request::Request<'static>>,
            mut sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
        ) -> Result<(), tensorfold_engine::engine::SubmitError> {
            sink.event(id, tensorfold_engine::event::Event::Prefilled(0));
            sink.event(id, tensorfold_engine::event::Event::Tokens(&self.tokens));
            sink.event(
                id,
                tensorfold_engine::event::Event::Finished(tensorfold_engine::event::Finished {
                    reason: tensorfold_engine::event::Reason::Stop,
                    stats: tensorfold_engine::event::Stats::default(),
                    message: String::new(),
                    failure_code: None,
                }),
            );
            Ok(())
        }
        fn cancel(&self, _id: tensorfold_engine::Id) {}
        fn status(&self, _s: &mut [u32]) -> tensorfold_engine::engine::Status {
            tensorfold_engine::engine::Status::default()
        }
        fn memory(&self, _reset: bool) -> Option<tensorfold_engine::engine::Memory> {
            None
        }
    }

    fn test_state(tag: &str, log: Option<std::path::PathBuf>, replies: bool) -> Arc<crate::AppState> {
        let dir = test_temp_dir(tag);
        let template = tensorfold_core::ChatTemplate::open(&dir).expect("template");
        let text = Arc::new(crate::Text::read(
            test_byte_tokenizer(),
            template,
            vec![301],
        ));
        let mut config = crate::Config::new("fake-model".into());
        config.model_ids = vec!["fake-model".into()];
        config.enable_thinking = false;
        config.use_drafts = false;
        config.request_log = log;
        config.request_log_replies = replies;
        let engine: Arc<dyn tensorfold_engine::Engine> = Arc::new(TestEngine {
            tokens: vec![b'h' as u32, b'i' as u32],
        });
        Arc::new(crate::AppState::new(config).with_engine(engine, text))
    }

    /// Port-added: the wired /api routes answer tags/show/ps/version and
    /// refuse unknown options by name in OpenAI's error shape.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ollama_http_tags_show_ps_version_and_option_refusals() {
        use axum::body::Body;
        use axum::http::{Request as HttpRequest, StatusCode};
        use tower::util::ServiceExt;
        let state = test_state("routes", None, false);
        let app = crate::routes::router(state);
        let get = |path: &str| {
            HttpRequest::builder()
                .uri(path)
                .body(Body::empty())
                .unwrap()
        };
        let tags = app.clone().oneshot(get("/api/tags")).await.unwrap();
        assert_eq!(tags.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(tags.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["models"][0]["name"], json!("fake-model"));
        assert!(value["models"][0].get("modified_at").is_none());
        assert!(value["models"][0].get("size").is_none());
        let show = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/api/show")
                    .header("content-type", "application/json")
                    .body(Body::from("{\"model\":\"fake-model\"}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(show.status(), StatusCode::OK);
        let show_bytes = axum::body::to_bytes(show.into_body(), usize::MAX).await.unwrap();
        let show_json: Value = serde_json::from_slice(&show_bytes).unwrap();
        assert_eq!(show_json["modelfile"], json!(""));
        assert!(show_json["template"].as_str().unwrap().contains("["));
        let version = app.clone().oneshot(get("/api/version")).await.unwrap();
        assert_eq!(version.status(), StatusCode::OK);
        let ps = app.clone().oneshot(get("/api/ps")).await.unwrap();
        assert_eq!(ps.status(), StatusCode::OK);
        let hot = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/api/chat")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        "{\"model\":\"fake-model\",\"messages\":[{\"role\":\"user\",\"content\":\"H\"}],\"options\":{\"temperature\":\"hot\"}}",
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(hot.status(), StatusCode::BAD_REQUEST);
        let hot_bytes = axum::body::to_bytes(hot.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&hot_bytes).contains("temperature"));
        let unknown = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/api/chat")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        "{\"model\":\"fake-model\",\"messages\":[{\"role\":\"user\",\"content\":\"H\"}],\"options\":{\"num_gpu\":1}}",
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unknown.status(), StatusCode::BAD_REQUEST);
        let unknown_bytes = axum::body::to_bytes(unknown.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&unknown_bytes).contains("num_gpu"));
    }

    /// Port-added: wired chat and generate endpoints answer NDJSON, stream
    /// deltas then one done line, and pair request/reply log records by id.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ollama_http_chat_generate_ndjson_and_request_log_pairing() {
        use axum::body::Body;
        use axum::http::{Request as HttpRequest, StatusCode};
        use tower::util::ServiceExt;
        let dir = test_temp_dir("log");
        let log = dir.join("requests.jsonl");
        let state = test_state("chat-route", Some(log.clone()), true);
        let app = crate::routes::router(state);
        let post = |path: &str, body: &str| {
            HttpRequest::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        let whole = app
            .clone()
            .oneshot(post(
                "/api/chat",
                "{\"model\":\"fake-model\",\"messages\":[{\"role\":\"user\",\"content\":\"H\"}],\"stream\":false,\"options\":{\"temperature\":0,\"num_predict\":8,\"seed\":1234}}",
            ))
            .await
            .unwrap();
        assert_eq!(whole.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(whole.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
        assert_eq!(lines.len(), 1);
        let row: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(row["done"], json!(true));
        assert_eq!(row["message"]["content"], json!("hi"));
        assert_eq!(row["done_reason"], json!("stop"));
        assert!(row["prompt_eval_count"].is_number());
        assert_eq!(row["eval_count"], json!(2));
        assert_eq!(row["token_ids"], json!([104, 105]));
        assert_eq!(row["created_at"].as_str().unwrap().len(), 20);
        let streamed = app
            .clone()
            .oneshot(post(
                "/api/generate",
                "{\"model\":\"fake-model\",\"prompt\":\"H\",\"stream\":true,\"options\":{\"temperature\":0}}",
            ))
            .await
            .unwrap();
        assert_eq!(streamed.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(streamed.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8_lossy(&bytes);
        let rows: Vec<Value> = text
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(rows.len() >= 2);
        let joined: String = rows
            .iter()
            .filter(|r| r["done"] == json!(false))
            .filter_map(|r| r["response"].as_str())
            .collect();
        assert_eq!(joined, "hi");
        let last = rows.last().unwrap();
        assert_eq!(last["done"], json!(true));
        assert_eq!(last["response"], json!(""));
        // request/reply log lines pair by id
        let logged = std::fs::read_to_string(&log).unwrap();
        let values: Vec<Value> = logged
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let requests: Vec<&Value> = values
            .iter()
            .filter(|v| v["type"] == json!("request"))
            .collect();
        let replies: Vec<&Value> = values
            .iter()
            .filter(|v| v["type"] == json!("reply"))
            .collect();
        assert_eq!(requests.len(), 2, "{values:?}");
        assert_eq!(replies.len(), 2, "{values:?}");
        for i in 0..2 {
            assert_eq!(requests[i]["id"], replies[i]["id"]);
        }
        assert_eq!(replies[0]["text"], json!("hi"));
        assert!(requests[0]["body"]["messages"][0]["content"]
            .as_str()
            .is_some_and(|s| s == "H"));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Port-added: the embed responses carry only Ollama's fields.
    #[test]
    fn ollama_embed_response_shapes() {
        let reply = json!({
            "data": [{"embedding": [0.5, 0.5]}],
            "usage": {"prompt_tokens": 3},
        });
        assert_eq!(
            embed_response("m", &reply),
            json!({"model": "m", "embeddings": [[0.5, 0.5]], "prompt_eval_count": 3})
        );
        assert_eq!(
            legacy_embed_response(&reply),
            json!({"embedding": [0.5, 0.5]})
        );
        // a refusal's error line keeps the message, or the fixed confidential words
        assert_eq!(
            error_line(&json!({"error": {"message": "bad"}})),
            json!({"error": "bad"})
        );
        // done line carries runtime counters and tensorfold token ids
        let last = json!({
            "tensorfold": {"prefill_seconds": 0.1, "seconds": 0.2, "token_ids": [2, 7, 1]},
            "usage": {"prompt_tokens": 4},
            "choices": [{"finish_reason": "stop"}],
        });
        let done = done_line("m", 0, false, false, "hi", Some(&last));
        assert_eq!(done["done"], json!(true));
        assert_eq!(done["done_reason"], json!("stop"));
        assert_eq!(done["eval_count"], json!(3));
        assert_eq!(done["token_ids"], json!([2, 7, 1]));
        assert_eq!(done["prompt_eval_count"], json!(4));
        assert_eq!(done["message"]["content"], json!("hi"));
        let delta = delta_line("m", 0, true, "x");
        assert_eq!(delta["response"], json!("x"));
        assert_eq!(delta["done"], json!(false));
    }
}
