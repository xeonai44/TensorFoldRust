//! A correction's exact greedy reference and default-sampler draws, with
//! unchanged prompt and explicit seeds.
//!
//! Port of `zig/src/server/slide_correction_ask.zig` (55 lines).

use crate::chat;
use crate::errors::Refused;
use crate::slide_correction::CorrectionError;
use crate::slide_talks::Turn;
use crate::state::AppState;
use serde_json::json;

pub const SAMPLES: usize = 3;
pub const MAX_TOKENS: i64 = 64;

/// One reply to `question`, optionally after `context`'s turns, at
/// `sample`'s seed (None: greedy) (upstream `slide_correction_ask.zig:12
/// ask`).
pub fn ask(
    state: &AppState,
    question: &str,
    context: &str,
    sample: Option<usize>,
) -> Result<chat::Reply, CorrectionError> {
    generate(state, question, context, sample, false, false)
}

/// The shortest-value reply (upstream `slide_correction_ask.zig:15 bare`).
pub fn bare(
    state: &AppState,
    question: &str,
    context: &str,
) -> Result<chat::Reply, CorrectionError> {
    generate(state, question, context, None, true, false)
}

/// The identical greedy request with every pocket neuron disabled (upstream
/// `slide_correction_ask.zig:20 base`).
pub fn base(
    state: &AppState,
    question: &str,
    context: &str,
) -> Result<chat::Reply, CorrectionError> {
    generate(state, question, context, None, false, true)
}

fn generate(
    state: &AppState,
    question: &str,
    context: &str,
    sample: Option<usize>,
    short: bool,
    shipped: bool,
) -> Result<chat::Reply, CorrectionError> {
    let mut messages: Vec<serde_json::Value> = Vec::new();
    if short {
        messages.push(json!({
            "role": "system",
            "content": "Give only the shortest answer value. No explanation or surrounding sentence."
        }));
    }
    let turns: Vec<Turn> = crate::slide_context::turns(state, context)
        .map_err(CorrectionError::from_refused)?;
    for t in &turns {
        messages.push(json!({"role": "user", "content": t[0]}));
        messages.push(json!({"role": "assistant", "content": t[1]}));
    }
    messages.push(json!({"role": "user", "content": question}));
    let mut fields = serde_json::Map::new();
    fields.insert("enable_thinking".into(), json!(false));
    fields.insert("draft".into(), json!(false));
    fields.insert("return_token_ids".into(), json!(true));
    if let Some(i) = sample {
        fields.insert("seed".into(), json!(1968 + i));
    } else {
        fields.insert("temperature".into(), json!(0.0));
    }
    let mut body = json!({
        "messages": messages,
        "fields": serde_json::Value::Object(fields),
        "max_tokens": MAX_TOKENS,
        "return_token_ids": true,
        "draft": false,
    });
    if let Some(i) = sample {
        body["seed"] = json!(1968 + i);
    } else {
        body["temperature"] = json!(0.0);
    }
    if shipped {
        body["untaught"] = json!(true);
    }
    let reply = chat::generate_with(state, &body)
        .map_err(|e| CorrectionError::Refused(e.message))?;
    if sample.is_some() {
        let sampling = reply
            .runtime
            .get("sampling")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if sampling == "greedy" {
            return Err(CorrectionError::Refused(
                "correction checks need a non-greedy default sampler: serve with a positive temperature"
                    .to_string(),
            ));
        }
    }
    Ok(reply)
}

/// The reply's token ids (upstream `slide_correction_ask.zig:47 ids`).
pub fn ids(reply: &chat::Reply) -> Result<Vec<u32>, CorrectionError> {
    crate::slide_ask::reply_ids(reply).map_err(|_| CorrectionError::CorrectionTokensMissing)
}

/// A Refused conversion helper for module callers.
impl CorrectionError {
    pub(crate) fn from_refused(r: Refused) -> CorrectionError {
        CorrectionError::Refused(r.message)
    }
}
