//! What a lesson asks the model and how replies become examples: chat
//! replies, continuations, token ids.
//!
//! Port of `zig/src/server/slide_ask.zig` (164 lines). Upstream calls
//! `chat.prepare`/`chat.generate` against the server itself; the port
//! rides `chat::generate_with` over the same `AppState`, passing the
//! lesson's internal request fields (`untaught`, `decide`,
//! `return_token_ids`) through the body.

use crate::chat;
use crate::errors::Refused;
use crate::slide_lesson::Example;
use crate::slide_talks::Turn;
use crate::state::AppState;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// a thinking reply a check reads at most: reasoning, then what the
/// user sees (upstream `slide_ask.zig:15 think_reply`)
pub const THINK_REPLY: i64 = 320;

/// reasoning a check allows before the reply is forced (upstream
/// `slide_ask.zig:17 think_budget`)
pub const THINK_BUDGET: i64 = 224;

fn message(role: &str, content: &str) -> Value {
    json!({ "role": role, "content": content })
}

/// The tokens of `text` without special tokens (upstream
/// `slide_ask.zig:19 encode`).
pub fn encode(state: &AppState, text: &str) -> Result<Vec<u32>, Refused> {
    let Some(lock) = state.text.as_ref() else {
        return Err(Refused::server("the server has no model's text loaded"));
    };
    Ok(lock.tokenizer.encode(text))
}

/// The turn's end after a reply that finished, none after one cut short
/// (upstream `slide_ask.zig:24 ending`).
pub fn ending(reply: &chat::Reply, end: &[u32]) -> Vec<u32> {
    if reply.finish_reason == "stop" {
        end.to_vec()
    } else {
        Vec::new()
    }
}

/// Render `messages` as the model reads them with the template's think
/// opener closed when thinking is off (upstream `prompt.renderIds`).
pub fn render_ids(
    state: &AppState,
    messages: &[Value],
    thinking: bool,
    generation: bool,
) -> Result<Vec<u32>, Refused> {
    let Some(text) = state.text.as_ref() else {
        return Err(Refused::server("the server has no model's text loaded"));
    };
    let options = tensorfold_core::RenderOptions {
        tools: None,
        add_generation_prompt: generation,
        enable_thinking: thinking,
        reasoning_effort: None,
    };
    let ids = tensorfold_core::render_ids(&text.template, &text.tokenizer, messages, options)
        .map_err(|e| Refused::server(format!("the template: {e}")))?;
    if !thinking && generation && !ids.is_empty() {
        let last = text.tokenizer.decode(&ids[ids.len() - 1..]);
        if crate::reply_text::py_strip(&last) == crate::reply_text::THINK_OPEN {
            if let Some(close) =
                text.tokenizer
                    .special_token_id(crate::reply_text::THINK_MARKERS.close)
            {
                let mut ids = ids;
                ids.push(close);
                return Ok(ids);
            }
        }
    }
    Ok(ids)
}

/// `question` as the model reads it when asked (no thinking, after a
/// system note when given), then `answer` and `end` (upstream
/// `slide_ask.zig:29 example`).
pub fn example(
    state: &AppState,
    system: Option<&str>,
    question: &str,
    answer: &str,
    end: &[u32],
) -> Result<Example, Refused> {
    let mut asked = Vec::new();
    if let Some(s) = system {
        asked.push(message("system", s));
    }
    asked.push(message("user", question));
    let head = render_ids(state, &asked, false, true)?;
    let body = encode(state, answer)?;
    let mut ids = head.clone();
    ids.extend_from_slice(&body);
    ids.extend_from_slice(end);
    Ok(Example {
        ids,
        start: head.len(),
        decide: crate::slide_lesson::decide_of(state, &head),
        subject: 0,
        value: 0,
        context: 0,
    })
}

/// `question` as the model reads it when asked: its prompt rows only
/// (upstream `slide_ask.zig:40 promptOnly`).
pub fn prompt_only(
    state: &AppState,
    system: Option<&str>,
    question: &str,
) -> Result<Example, Refused> {
    let mut asked = Vec::new();
    if let Some(s) = system {
        asked.push(message("system", s));
    }
    asked.push(message("user", question));
    let head = render_ids(state, &asked, false, true)?;
    if head.len() < 3 {
        return Err(Refused::request("a question renders too short to route"));
    }
    Ok(Example {
        ids: head.clone(),
        start: head.len() - 1,
        decide: crate::slide_lesson::decide_of(state, &head),
        subject: 0,
        value: 0,
        context: 0,
    })
}

/// `question` as a router reads it after an unrelated exchange
/// (upstream `slide_ask.zig:51 promptAfter`).
pub fn prompt_after(
    state: &AppState,
    before: &Turn,
    question: &str,
) -> Result<Example, Refused> {
    let asked = [
        message("user", &before[0]),
        message("assistant", &before[1]),
        message("user", question),
    ];
    let head = render_ids(state, &asked, false, true)?;
    if head.len() < 3 {
        return Err(Refused::request("a question renders too short to route"));
    }
    Ok(Example {
        ids: head.clone(),
        start: head.len() - 1,
        decide: crate::slide_lesson::decide_of(state, &head),
        subject: 0,
        value: 0,
        context: 0,
    })
}

/// One greedy continuation of `ids` as they stand, past any template,
/// `max_tokens` at most (upstream `slide_ask.zig:151 continueIds`). The
/// port rides `chat::generate_with`'s raw prompt-ids path (`prompt` as an
/// integer list), which renders no template and turns thinking off.
pub fn continue_ids(
    state: &AppState,
    ids: &[u32],
    max_tokens: i64,
) -> Result<chat::Reply, Refused> {
    let body = json!({
        "prompt": ids,
        "fields": { "enable_thinking": false, "temperature": 0.0 },
        "max_tokens": max_tokens,
        "temperature": 0.0,
    });
    chat::generate_with(state, &body)
}

/// One greedy reply without thinking to `user`, after a system note when
/// given (upstream `slide_ask.zig:60 ask`).
pub fn ask(
    state: &AppState,
    system: Option<&str>,
    user: &str,
    max_tokens: i64,
) -> Result<chat::Reply, Refused> {
    let mut list = Vec::new();
    if let Some(s) = system {
        list.push(message("system", s));
    }
    list.push(message("user", user));
    let body = json!({
        "messages": list,
        "fields": { "enable_thinking": false, "temperature": 0.0 },
        "max_tokens": max_tokens,
        "temperature": 0.0,
    });
    chat::generate_with(state, &body)
}

/// One greedy reply without thinking to `user` asked after conversation
/// `before`; `shipped`: from the model as shipped (upstream
/// `slide_ask.zig:73 askIn`).
pub fn ask_in(
    state: &AppState,
    before: &[Turn],
    user: &str,
    max_tokens: i64,
    shipped: bool,
) -> Result<chat::Reply, Refused> {
    let mut list = Vec::new();
    for t in before {
        list.push(message("user", &t[0]));
        list.push(message("assistant", &t[1]));
    }
    list.push(message("user", user));
    let mut body = json!({
        "messages": list,
        "fields": { "enable_thinking": false, "temperature": 0.0 },
        "max_tokens": max_tokens,
        "temperature": 0.0,
    });
    if shipped {
        body["untaught"] = json!(true);
    }
    chat::generate_with(state, &body)
}

/// A stable seed for a lesson's extra wordings: the system and user text
/// apart, so a run repeats (upstream `slide_ask.zig:93 lessonSeed`).
fn lesson_seed(system: Option<&str>, user: &str) -> u64 {
    let mut h = Sha256::new();
    if let Some(s) = system {
        h.update(s.as_bytes());
    }
    h.update(b"\x00");
    h.update(user.as_bytes());
    let d = h.finalize();
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

/// One greedy reply as `ask` gives it, from the model as shipped
/// (upstream `slide_ask.zig:104 askBase`).
pub fn ask_base(
    state: &AppState,
    system: Option<&str>,
    user: &str,
    max_tokens: i64,
) -> Result<chat::Reply, Refused> {
    ask_base_at(state, system, user, max_tokens, 0.0)
}

/// `ask_base` sampled at `temperature`, using the server's seed policy
/// (upstream `slide_ask.zig:109 askBaseAt`).
pub fn ask_base_at(
    state: &AppState,
    system: Option<&str>,
    user: &str,
    max_tokens: i64,
    temperature: f64,
) -> Result<chat::Reply, Refused> {
    let mut list = Vec::new();
    if let Some(s) = system {
        list.push(message("system", s));
    }
    list.push(message("user", user));
    let seed = lesson_seed(system, user) as i64;
    let mut fields = json!({
        "enable_thinking": false,
        "temperature": temperature,
    });
    let mut body = json!({
        "messages": list,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "untaught": true,
    });
    if !state.config.prompt_seed {
        // Extra wordings repeat: seeded from the lesson's text, unless
        // --prompt-seed's own seed policy is on (upstream askBaseAt).
        fields["seed"] = json!(seed);
        body["fields"] = fields;
        body["seed"] = json!(seed);
    } else {
        body["fields"] = fields;
    }
    chat::generate_with(state, &body)
}

/// One greedy reply with thinking on, its reasoning bounded (upstream
/// `slide_ask.zig:126 askThinking`).
pub fn ask_thinking(state: &AppState, user: &str) -> Result<chat::Reply, Refused> {
    thinking_from(state, user, false)
}

/// `ask_thinking` from the model as shipped (upstream `slide_ask.zig:131
/// askThinkingBase`).
pub fn ask_thinking_base(state: &AppState, user: &str) -> Result<chat::Reply, Refused> {
    thinking_from(state, user, true)
}

fn thinking_from(state: &AppState, user: &str, shipped: bool) -> Result<chat::Reply, Refused> {
    let asked = [message("user", user)];
    let fields = json!({
        "enable_thinking": true,
        "temperature": 0.0,
        "thinking_budget": THINK_BUDGET,
    });
    let mut body = json!({
        "messages": asked,
        "fields": fields,
        "max_tokens": THINK_REPLY,
        "temperature": 0.0,
        "thinking_budget": THINK_BUDGET,
    });
    if shipped {
        body["untaught"] = json!(true);
    }
    chat::generate_with(state, &body)
}

/// `question` with thinking on, when the template opens the reasoning
/// there (else None) (upstream slide_think.zig:32 thinkingHead).
pub fn thinking_head(state: &AppState, question: &str) -> Result<Option<Vec<u32>>, Refused> {
    let asked = [message("user", question)];
    let head = render_ids(state, &asked, true, true)?;
    if head.is_empty() {
        return Ok(None);
    }
    let Some(text) = state.text.as_ref() else {
        return Ok(None);
    };
    let tail = text
        .tokenizer
        .decode(&head[head.len().saturating_sub(3)..]);
    if !tail.trim_end_matches([' ', '\t', '\r', '\n']).ends_with(crate::reply_text::THINK_OPEN)
    {
        return Ok(None);
    }
    Ok(Some(head))
}

/// The token ids of a reply that asked for them (upstream
/// `slide_correction_ask.zig:47 ids`).
pub fn reply_ids(reply: &chat::Reply) -> Result<Vec<u32>, &'static str> {
    let Some(words) = reply.runtime.get("token_ids").and_then(Value::as_array) else {
        return Err("CorrectionTokensMissing");
    };
    let mut out = Vec::with_capacity(words.len());
    for w in words {
        let Some(n) = w.as_u64().and_then(|v| u32::try_from(v).ok()) else {
            return Err("CorrectionTokensMissing");
        };
        out.push(n);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the stable lesson seed separates system and user and
    /// repeats across calls.
    #[test]
    fn lesson_seed_separates_its_parts_and_repeats() {
        let a = lesson_seed(None, "What is my dog called?");
        let b = lesson_seed(None, "What is my dog called?");
        assert_eq!(a, b);
        assert_ne!(a, lesson_seed(Some("s"), "What is my dog called?"));
        assert_ne!(
            lesson_seed(Some("a"), "bc"),
            lesson_seed(Some("ab"), "c")
        );
    }
}
