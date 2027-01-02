//! The unified host-safe `openai.plan` field ordering shared by the chat and
//! completion routes and `serve --check-request`.
//!
//! Port of the pure-host checks of `zig/src/server/openai.zig:119-193`:
//! numeric coercion, modalities, logprob/choice fields, message normalization,
//! deferred tools and active tools, completion prompt lists, the legacy prompt
//! and FIM suffix checks, sampling/grammar/thinking fields, choice conflicts
//! (logprobs, required call, Cortheon), streamed progress, cache salt,
//! `kept_probs`, `completion_echo`/`prompt_logprobs`, `parallel_tool_calls`
//! policy and token streams, all in upstream's order. The route-level prepare
//! still renders and enforces the engine-bound window/call/feature checks.

use crate::errors::{Kind, Refused};
use crate::state::AppState;
use serde_json::Value;

/// The validated plan's host fields the routes and the dry run need.
///
/// Upstream: `openai.Plan` (openai.zig:109).
#[derive(Clone, Debug)]
pub struct Plan {
    /// The body after `fields.parseNumbers`.
    pub body: Value,
    pub stream: bool,
    pub token_stream: bool,
    pub separate_usage: bool,
    pub named: String,
    /// A raw completion's list of prompts, each its own choice.
    pub prompts: Vec<String>,
    /// ``n``: engine requests on the one prompt.
    pub choices: u32,
    pub logprobs: Option<u8>,
    pub prompt_logprobs: Option<u8>,
    pub kept_probs: bool,
    pub cache_salt: u64,
    pub echo: crate::completion_echo::Echo,
    /// The sampling-ish fields with the thinking fields and required/single
    /// call flags (`input.fields`).
    pub fields: Value,
    /// `parallel_tool_calls: false`: one call kept, tool_calls dropped on the stream.
    pub policy_single: bool,
    /// The normalized message list for a chat (or a completion with messages);
    /// the default empty array otherwise.
    pub messages: Value,
    /// The active offered tools after `tool_specs.active`.
    pub tools: Vec<Value>,
    /// The request's resolved `fields` thinking switch/effort for the renderer.
    pub thinking: crate::fields::Thinking,
    /// The handover scope the request's id and token reach (0: shared cache).
    ///
    /// Upstream: `input.scope` (openai.zig:173).
    pub scope: u64,
    /// A continued final message (continue_final_message / Messages prefill).
    ///
    /// Upstream: `input.prefill` (openai.zig:138).
    pub prefill: bool,
    /// `type: "function"`-style helper unavailable here: set by the caller when
    /// a route names the grammar field (`openai.Input.format`).
    pub format: Option<String>,
    /// Whether the request is a chat completion (`is_chat`).
    pub is_chat: bool,
    /// A completion's resolved prompt (messages when non-empty, else the
    /// legacy/FIM prompt); None for chat and message completions.
    pub completion_prompt: Option<crate::chat::CompletionPrompt>,
    /// End tokens a completion's FIM `suffix` adds to the model's eos.
    pub extra_eos: Vec<u32>,
}

/// The request body validated in upstream `openai.plan` order, the engine
/// never asked. A refusal is its request/server kind as the plan raises it.
///
/// Upstream: `plan` (openai.zig:119).
///
/// # Errors
/// [`Refused`] for the first plan-stage refusal in upstream field order.
pub fn plan(
    state: &AppState,
    is_chat: bool,
    raw: &Value,
    format: Option<&str>,
    skip_request_log: bool,
    request_id: Option<&str>,
) -> Result<Plan, Refused> {
    // first, so a refusal below still pairs its 400 reply with the request line
    // that named the id (openai.zig:122-125).
    if !skip_request_log {
        if let Some(path) = &state.config.request_log {
            if state.config.request_log_replies {
                crate::request_log::append_request(
                    path,
                    request_id,
                    raw,
                    crate::request_log::FILE_LIMIT,
                );
            }
        }
    }
    // first: fields.parseNumbers (openai.zig:120)
    crate::fields::require_object(raw)?;
    let body = crate::fields::parse_numbers(raw).map_err(Refused::request)?;
    crate::fields::validate_modalities(&body).map_err(Refused::request)?;
    let text = state.text.as_ref();
    let asked = if is_chat {
        body.get("logprobs").is_some_and(crate::pyrepr::truthy)
    } else {
        body.get("logprobs").is_some_and(|v| !v.is_null())
    };
    let exact_bytes = asked
        && state.engine_info.as_ref().is_some_and(|i| i.logprobs)
        && text.is_some_and(|t| t.tokenizer.token_bytes(0).is_some());
    let logprobs = if is_chat {
        crate::fields::probability_options(&body, exact_bytes)
    } else {
        crate::fields::completion_logprobs(&body, exact_bytes)
    }
    .map_err(Refused::request)?;
    let choices = crate::fields::choice_count(&body).map_err(Refused::request)?;
    // the request body appended when a log is named, before the later plan
    // checks can refuse it (openai.zig:132-134).
    if !skip_request_log {
        if let Some(path) = &state.config.request_log {
            if !state.config.request_log_replies {
                crate::request_log::append(path, &body, crate::request_log::FILE_LIMIT);
            }
        }
    }
    // input: messages, prefill and tools (openai.zig:126-139)
    let late_system = text.map(|t| t.late_system).unwrap_or("system");
    let needs_user = text.is_some_and(|t| t.needs_user_after_tool);
    let has_messages = is_chat
        || body
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|m| !m.is_empty());
    let normalized: Option<Vec<Value>> = if has_messages {
        Some(
            crate::messages::normalize_with(
                body.get("messages"),
                late_system,
                needs_user,
                state.media(),
            )
            .map_err(Refused::request)?,
        )
    } else {
        None
    };
    let normalized = normalized.map(crate::messages::tool_arguments);
    let prefill = if is_chat {
        let messages = Value::Array(normalized.clone().unwrap_or_default());
        crate::prefill::asked(&body, &messages).map_err(Refused::request)?
    } else {
        false
    };
    let template_reads = text.is_some_and(|t| crate::deferred_tools::native(t.template.source()));
    let mut resolved: Vec<Value> = if let Some(messages) = &normalized {
        let resolved = crate::deferred_tools::resolve(
            &Value::Array(messages.clone()),
            body.get("tools"),
            template_reads,
        )?;
        resolved.as_array().cloned().unwrap_or_default()
    } else {
        Vec::new()
    };
    if state
        .engine_info
        .as_ref()
        .is_some_and(|i| i.name == "flashnext-zig")
    {
        crate::messages::order_parallel_results(&mut resolved);
    }
    let active_tools = if is_chat {
        crate::tool_specs::active(body.get("tools"), body.get("tool_choice"))
            .map_err(Refused::other)?
    } else {
        Vec::new()
    };
    let prompts = if !is_chat && resolved.is_empty() {
        crate::prompt_list::texts(body.get("prompt"))?
    } else {
        Vec::new()
    };
    if choices > 1 && !prompts.is_empty() {
        return Err(Refused::request(
            "n above 1 cannot be served with a list of prompts",
        ));
    }
    let completion = if !is_chat {
        crate::chat::completion_input(state, &body, !resolved.is_empty(), &prompts)?
    } else {
        crate::chat::CompletionInput {
            prompt: None,
            extra_eos: Vec::new(),
        }
    };
    // The request's fields object (openai.zig:139-155)
    let levels: Vec<&str> = text
        .map(|t| t.effort_levels.iter().map(String::as_str).collect())
        .unwrap_or_default();
    let thinking = crate::fields::thinking_fields(&body, &levels).map_err(Refused::request)?;
    let mut fields = crate::chat::fields_object(&body, &thinking);
    if !active_tools.is_empty() && crate::tool_specs::choice_requires_call(body.get("tool_choice"))
    {
        fields["tool_call_required"] = serde_json::json!(true);
    }
    if let Some(p) = body.get("parallel_tool_calls") {
        if p.as_bool() == Some(false) {
            fields["tool_call_single"] = serde_json::json!(true);
        }
    }
    // grammar refusal (openai.zig:145)
    if let Err(m) = crate::grammar::refusal(&body) {
        return Err(Refused::request(m));
    }
    if choices > 1
        && (logprobs.is_some()
            || fields.get("tool_call_required").and_then(Value::as_bool) == Some(true))
    {
        return Err(Refused::request(
            "n above 1 cannot be served with logprobs or a required tool call",
        ));
    }
    if choices > 1 && state.cortheon.is_some() {
        let messages = Value::Array(resolved.clone());
        let delivered = crate::messages::normalize_with(
            body.get("messages"),
            late_system,
            needs_user,
            state.media(),
        )
        .map(crate::messages::tool_arguments)
        .unwrap_or_default();
        let input = crate::cortheon::cortheon::Input {
            messages: if is_chat { delivered } else { resolved.clone() },
            tools: active_tools.clone(),
            cache_salt: 0,
            fields: fields.clone(),
        };
        if crate::cortheon::cortheon::engages(state.cortheon.as_deref(), raw, &input) {
            let _ = messages;
            return Err(Refused::request(
                "n above 1 is not served by --cortheon's turn loop: send \"cortheon\": false",
            ));
        }
    }
    // thinking fields into the sampling object (openai.zig:166-171)
    if let Some(e) = &thinking.effort {
        fields["reasoning_effort"] = serde_json::json!(e);
    }
    if let Some(on) = thinking.enable {
        fields["enable_thinking"] = serde_json::json!(on);
    }
    if let Some(c) = thinking.clear {
        fields["clear_thinking"] = serde_json::json!(c);
    }
    if let Some(arr) = body
        .get("chat_template_kwargs")
        .and_then(|k| k.get("hidden_tools"))
        .filter(|h| h.is_array())
    {
        fields["hidden_tools"] = arr.clone();
    }
    // The handover scope the request runs in (#2349, openai.zig:173): checked
    // before the streamed-progress and cache-salt stage, as upstream orders it.
    let scope = if let Some(hv) = body.get("handover") {
        let now_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as i128)
            .unwrap_or(0);
        match crate::handover_routes::scope_of(&state.handovers, state.config.handover, hv, now_ns)
        {
            Ok(scope) => scope,
            Err(problem) => {
                return Err(Refused::handover(
                    problem.status,
                    problem.code,
                    problem.message,
                ));
            }
        }
    } else {
        0
    };
    let stream = body.get("stream").is_some_and(crate::pyrepr::truthy);
    if stream
        && body
            .get("return_progress")
            .is_some_and(crate::pyrepr::truthy)
        && (choices > 1 || !prompts.is_empty())
    {
        return Err(Refused::request(
            "return_progress cannot be served with n above 1 or a list of prompts",
        ));
    }
    let cache_salt = crate::cache_salt::field(&state.tool_ids, &body)?;
    let kept_probs = crate::kept_probs::asked(&body, logprobs)?;
    let prompt_rows = state
        .engine_info
        .as_ref()
        .is_some_and(|i| i.prompt_logprobs);
    let prompt_logprobs = crate::fields::prompt_logprobs(&body, !is_chat, stream, prompt_rows)
        .map_err(Refused::request)?;
    let echo = crate::completion_echo::plan(&body, !is_chat, stream, prompt_rows)
        .map_err(Refused::request)?;
    let policy_single = match body.get("parallel_tool_calls") {
        Some(p) => {
            let Some(b) = p.as_bool() else {
                return Err(Refused::request("parallel_tool_calls must be a boolean"));
            };
            !b
        }
        None => false,
    };
    let token_stream =
        crate::token_stream::requested(&body, stream, state.config.cortheon && is_chat)?;
    let named = crate::chat::reply_model(state, &body);
    let separate_usage = body
        .get("stream_options")
        .and_then(Value::as_object)
        .is_some_and(|o| o.get("include_usage").is_some_and(crate::pyrepr::truthy));
    Ok(Plan {
        body,
        stream,
        token_stream,
        separate_usage,
        named,
        prompts,
        choices,
        logprobs,
        prompt_logprobs,
        kept_probs,
        cache_salt,
        echo,
        fields,
        policy_single,
        messages: Value::Array(resolved),
        tools: active_tools,
        thinking,
        scope,
        prefill,
        format: format.map(str::to_string),
        is_chat,
        completion_prompt: completion.prompt,
        extra_eos: completion.extra_eos,
    })
}

/// The status and error body a plan refusal produces on the route named by
/// `is_chat`: the field is `messages` or `prompt`, and `Other`/`Server` use
/// their bare message (the empty type).
///
/// Upstream: `openai.zig:86 errorBody` + `failStatus`/`status` (openai.zig:80,
/// errors.zig:46).
#[must_use]
pub fn refusal_status(refused: &Refused) -> u16 {
    if matches!(refused.kind, Kind::Other | Kind::Server) {
        500
    } else {
        refused.status()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn now_ns() -> i128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as i128)
            .unwrap_or(0)
    }

    fn chat_body(handover: Value) -> Value {
        json!({
            "model": "m",
            "max_tokens": 4,
            "messages": [{"role": "user", "content": "x"}],
            "handover": handover,
        })
    }

    /// Port-added: the plan resolves the handover scope after the thinking
    /// fields and before the streamed-progress stage (openai.zig:173), refuses
    /// an unknown pair with the handover status and code, and ignores the
    /// field when --handover is off (`handover_routes.zig:42 scopeOf`).
    #[test]
    fn plan_checks_the_handover_scope_when_enabled() {
        let mut config = crate::Config::new("m".into());
        config.handover = false;
        let off = crate::AppState::new(config);
        let invalid = json!({"id": "bad", "token": "bad"});
        let off_plan =
            super::plan(&off, true, &chat_body(invalid.clone()), None, false, None).unwrap();
        assert_eq!(off_plan.scope, 0, "handover off ignores the field");

        let mut config = crate::Config::new("m".into());
        config.handover = true;
        let on = crate::AppState::new(config);
        let unknown = json!({
            "id": "00112233445566778899aabbccddeeff",
            "token": "a".repeat(64),
        });
        let refused = super::plan(&on, true, &chat_body(unknown), None, false, None).unwrap_err();
        assert_eq!(refused.status(), 404);
        assert_eq!(refused.code.as_deref(), Some("handover_not_found"));
        assert_eq!(
            refused.message,
            "this handover's id and token reach no scope here"
        );
        let body = crate::errors::error_body(&refused, "messages");
        assert_eq!(body["type"], json!("invalid_request_error"));
        assert_eq!(body["code"], json!("handover_not_found"));

        let made = on.handovers.make(now_ns());
        let mut wrong = made;
        wrong.token[0] ^= 1;
        let denied = super::plan(
            &on,
            true,
            &chat_body(json!({
                "id": crate::handover::hex(&made.id),
                "token": crate::handover::hex(&wrong.token),
            })),
            None,
            false,
            None,
        )
        .unwrap_err();
        assert_eq!(denied.status(), 403);
        assert_eq!(denied.code.as_deref(), Some("handover_denied"));
        let valid = json!({
            "id": crate::handover::hex(&made.id),
            "token": crate::handover::hex(&made.token),
        });
        let on_plan = super::plan(&on, true, &chat_body(valid), None, false, None).unwrap();
        assert_eq!(on_plan.scope, made.scope);
    }

    fn log_path(tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "tf-plan-log-{}-{}-{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("requests.jsonl");
        (dir, path)
    }

    fn log_lines(path: &std::path::Path) -> Vec<Value> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// Port-added: `openai.plan` writes the request log line at the plan
    /// stage in upstream order (`openai.zig:122-134`): the typed request
    /// record before `parseNumbers` when replies are on, the numeric-coerced
    /// body after `choiceCount` when replies are off, and nothing when
    /// `skip_request_log` is set (`--check-request`).
    #[test]
    fn plan_logs_at_plan_stage_and_honors_skip_request_log() {
        // plain request line (request_log_replies off)
        let (dir, path) = log_path("plain");
        let mut config = crate::Config::new("m".into());
        config.request_log = Some(path.clone());
        config.request_log_replies = false;
        let state = crate::AppState::new(config);
        let body = json!({
            "model": "m",
            "max_tokens": 4,
            "temperature": "0.5",
            "messages": [{"role": "user", "content": "x"}],
        });
        super::plan(&state, true, &body, None, true, Some("chatcmpl-skip")).unwrap();
        assert!(!path.exists(), "skip_request_log writes no plain body line");
        super::plan(&state, true, &body, None, false, Some("chatcmpl-x")).unwrap();
        let lines = log_lines(&path);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["temperature"], json!(0.5), "parse_numbers coerce");
        // a refusal after choiceCount still pairs its body line: the log is
        // written before messages/grammar checks.
        let refused = super::plan(
            &state,
            true,
            &json!({
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "response_format": {"type": "banana"},
            }),
            None,
            false,
            None,
        )
        .unwrap_err();
        assert!(refused.message.contains("response_format"));
        assert_eq!(log_lines(&path).len(), 2);
        // an early refusal before choiceCount writes nothing.
        let early = super::plan(
            &state,
            true,
            &json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "logprobs": "bad"}),
            None,
            false,
            None,
        )
        .unwrap_err();
        assert!(early.message.contains("logprobs"), "{}", early.message);
        assert_eq!(log_lines(&path).len(), 2);
        let _ = std::fs::remove_dir_all(dir);

        // typed request record (request_log_replies on)
        let (dir, path) = log_path("typed");
        let mut config = crate::Config::new("m".into());
        config.request_log = Some(path.clone());
        config.request_log_replies = true;
        let state = crate::AppState::new(config);
        super::plan(&state, true, &body, None, true, Some("chatcmpl-skip")).unwrap();
        assert!(!path.exists(), "skip_request_log writes no typed line");
        super::plan(&state, true, &body, None, false, Some("chatcmpl-abc")).unwrap();
        let lines = log_lines(&path);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["type"], json!("request"));
        assert_eq!(lines[0]["id"], json!("chatcmpl-abc"));
        assert_eq!(lines[0]["body"], body);
        // the typed line is written before parseNumbers, so even a non-object
        // raw body pairs its refusal with a request line under its id.
        let _ =
            super::plan(&state, true, &json!(5), None, false, Some("chatcmpl-bad")).unwrap_err();
        let lines = log_lines(&path);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1]["id"], json!("chatcmpl-bad"));
        super::plan(&state, true, &json!(5), None, true, Some("chatcmpl-skip2")).unwrap_err();
        assert_eq!(log_lines(&path).len(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }
}
