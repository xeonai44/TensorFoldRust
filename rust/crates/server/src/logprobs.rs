//! OpenAI ``logprobs`` on a chat reply: which requests may ask, and
//! ``choices[0].logprobs`` from the engine's rows.
//!
//! Port of `zig/src/server/logprobs.zig` (55 lines).

use crate::state::Text;
use serde_json::{json, Map, Value};

/// The rows are cut where the text is: after the end-of-thinking token,
/// which must be a token of its own. Upstream: `admit` (logprobs.zig:15) —
/// it reads nothing of the server but that token, which the caller hands it.
pub fn admit(
    think_end: Option<u32>,
    thinking: bool,
    think_budget: u32,
    count: u8,
) -> Result<u8, String> {
    if thinking && think_end.is_none() {
        return Err(
            "logprobs with thinking on need the template's end-of-thinking marker as one token"
                .into(),
        );
    }
    if think_budget > 0 {
        return Err("logprobs support nonstreamed chat without tools, stop strings, structured output or a thinking budget".into());
    }
    Ok(count)
}

/// ``choices[0].logprobs`` for the answer's tokens: after the first
/// end-of-thinking token and dropped newlines. Upstream: `value`
/// (logprobs.zig:26) — the rows out of step, or a forced token without a
/// logprob, fail the reply.
pub fn value(
    text: &Text,
    thinking: bool,
    tokens: &[u32],
    rows: &[tensorfold_engine::LogprobRow],
) -> Result<Value, String> {
    value_opts(
        text,
        thinking,
        tokens,
        rows,
        crate::kept_probs::Opts {
            shown: tensorfold_engine::MAX_TOP as u8,
            kept: false,
            sampling: None,
        },
    )
}

/// `value` with the print options (shown count, kept sets) the request asked for.
pub fn value_opts(
    text: &Text,
    thinking: bool,
    tokens: &[u32],
    rows: &[tensorfold_engine::LogprobRow],
    opts: crate::kept_probs::Opts,
) -> Result<Value, String> {
    if rows.len() < tokens.len() {
        return Err("the engine gave fewer logprob rows than reply tokens".into());
    }
    let mut start = 0;
    if thinking {
        let Some(end) = text.think_end else {
            return Err("logprobs: the end-of-thinking marker is not a token".into());
        };
        start = tokens
            .iter()
            .position(|t| *t == end)
            .map(|at| at + 1)
            .unwrap_or(tokens.len());
        // The think close's framing newlines drop
        while start < tokens.len() {
            let Some(bytes) = text.tokenizer.token_bytes(tokens[start]) else {
                break;
            };
            if bytes.is_empty() || bytes.iter().any(|b| *b != b'\n') {
                break;
            }
            start += 1;
        }
    }
    let mut content = Vec::with_capacity(tokens.len() - start);
    for (id, r) in tokens[start..].iter().zip(&rows[start..tokens.len()]) {
        if r.token != *id {
            return Err("the logprob rows are out of step with the reply's tokens".into());
        }
        if r.logprob.is_nan() {
            return Err("a forced reply token has no logprob".into());
        }
        let mut o = entry(text, *id, r.logprob);
        let shown = usize::from(r.count).min(usize::from(opts.shown));
        let top: Vec<Value> = r.ids[..shown]
            .iter()
            .zip(&r.logprobs[..shown])
            .map(|(alt, lp)| Value::Object(entry(text, *alt, *lp)))
            .collect();
        o.insert("top_logprobs".into(), Value::Array(top));
        if opts.kept {
            let kept = crate::kept_probs::value(text, r, opts.sampling)
                .map_err(|_| "the kept set could not be shown".to_string())?;
            o.insert("kept_probs".into(), kept);
        }
        content.push(Value::Object(o));
    }
    Ok(json!({"content": content}))
}

/// ``{token, logprob, bytes}``: the token's text, and its own bytes (a
/// partial UTF-8 sequence kept whole). Upstream: `entry` (logprobs.zig:50).
fn entry(text: &Text, id: u32, logprob: f32) -> Map<String, Value> {
    let bytes = text.tokenizer.token_bytes(id).unwrap_or_default();
    let mut o = Map::new();
    o.insert("token".into(), json!(text.tokenizer.decode(&[id])));
    o.insert("logprob".into(), json!(logprob));
    o.insert(
        "bytes".into(),
        Value::Array(bytes.iter().map(|b| json!(b)).collect()),
    );
    o
}


/// ``/v1/completions``' legacy ``logprobs`` from the chat form's rows;
/// ``text_offset`` counts on from `offset` chars. Upstream: `legacy`
/// (logprobs.zig:13).
pub fn legacy(rows: &Value, offset: &mut usize, kept: bool) -> Value {
    let items = rows
        .get("content")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut tokens = Vec::with_capacity(items.len());
    let mut lps = Vec::with_capacity(items.len());
    let mut tops = Vec::with_capacity(items.len());
    let mut offsets = Vec::with_capacity(items.len());
    for r in &items {
        let text = r
            .get("token")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        tokens.push(json!(text));
        lps.push(r.get("logprob").cloned().unwrap_or(Value::Null));
        let alts = r.get("top_logprobs").cloned().unwrap_or(Value::Null);
        tops.push(if alts.is_array() {
            by_text(&alts)
        } else {
            Value::Null
        });
        offsets.push(json!(*offset));
        *offset += crate::reply_text::char_count(&text);
    }
    let mut out = Map::new();
    out.insert("tokens".into(), Value::Array(tokens));
    out.insert("token_logprobs".into(), Value::Array(lps));
    out.insert("top_logprobs".into(), Value::Array(tops));
    out.insert("text_offset".into(), Value::Array(offsets));
    if let Some(k) = crate::kept_probs::legacy(&items, kept) {
        out.insert("kept_probs".into(), k);
    }
    Value::Object(out)
}

/// Alternatives as the legacy form keys them, each text to its logprob; of
/// two that decode alike, the first. Upstream: `byText` (logprobs.zig:39).
fn by_text(alternatives: &Value) -> Value {
    let mut alts = Map::new();
    if let Some(list) = alternatives.as_array() {
        for alt in list {
            let Some(token) = alt.get("token").and_then(Value::as_str) else {
                continue;
            };
            if !alts.contains_key(token) {
                alts.insert(
                    token.to_string(),
                    alt.get("logprob").cloned().unwrap_or(Value::Null),
                );
            }
        }
    }
    Value::Object(alts)
}

/// vLLM's ``prompt_logprobs``: null, then ``{id: {logprob, rank, decoded_token}}``
/// a token, the prompt token first. Upstream: `promptValue` (logprobs.zig:49).
pub fn prompt_value(
    text: &Text,
    rows: &[tensorfold_engine::LogprobRow],
    limit: u8,
) -> Value {
    let mut out = Vec::with_capacity(rows.len() + 1);
    out.push(Value::Null);
    for r in rows {
        let mut o = Map::new();
        prompt_entry(text, &mut o, r.token, r.logprob, r.rank as usize);
        let n = usize::from(r.count.min(limit)).min(r.ids.len()).min(r.logprobs.len());
        for (rank, (id, lp)) in r.ids[..n].iter().zip(&r.logprobs[..n]).enumerate() {
            if *id != r.token {
                prompt_entry(text, &mut o, *id, *lp, rank + 1);
            }
        }
        out.push(Value::Object(o));
    }
    Value::Array(out)
}

fn prompt_entry(text: &Text, o: &mut Map<String, Value>, id: u32, logprob: f32, rank: usize) {
    o.insert(
        id.to_string(),
        json!({
            "logprob": logprob,
            "rank": rank,
            "decoded_token": text.tokenizer.decode(&[id]),
        }),
    );
}

/// Why a row could not be rendered: rows out of step with tokens, or a forced token without a logprob.
///
/// Upstream: `error.Failed` (logprobs.zig:75).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowError {
    Failed,
}

/// One token's entry; a token the reply shows only part of keeps its row but shows those `bytes` and its ``token_id``.
///
/// Upstream: `rowValue` (logprobs.zig:105).
pub fn row_value(
    text: &Text,
    id: u32,
    row: &tensorfold_engine::LogprobRow,
    bytes: &[u8],
    cropped: bool,
    opts: crate::kept_probs::Opts,
) -> Result<Value, RowError> {
    let made = entries(text, &[id], &[*row], opts)?;
    let value = &made[0];
    if !cropped {
        return Ok(value.clone());
    }
    let mut o = value.as_object().cloned().unwrap_or_default();
    o.insert("token".into(), json!(valid_text(bytes)));
    o.insert(
        "bytes".into(),
        Value::Array(bytes.iter().map(|b| json!(*b)).collect()),
    );
    o.insert("token_id".into(), json!(id));
    Ok(Value::Object(o))
}

/// Each token's row as an entry with its top alternatives and, when asked, its kept set.
///
/// Upstream: `entries` (logprobs.zig:73).
fn entries(
    text: &Text,
    tokens: &[u32],
    rows: &[tensorfold_engine::LogprobRow],
    opts: crate::kept_probs::Opts,
) -> Result<Vec<Value>, RowError> {
    let mut content = Vec::with_capacity(tokens.len());
    for (id, r) in tokens.iter().zip(rows) {
        if r.token != *id || r.logprob.is_nan() {
            return Err(RowError::Failed);
        }
        let mut o = entry(text, *id, r.logprob);
        let shown = (r.count as usize).min(opts.shown as usize);
        let mut top = Vec::with_capacity(shown);
        for (alt, lp) in r.ids[..shown].iter().zip(&r.logprobs[..shown]) {
            top.push(Value::Object(entry(text, *alt, *lp)));
        }
        o.insert("top_logprobs".into(), Value::Array(top));
        if opts.kept {
            let kept = crate::kept_probs::value(text, r, opts.sampling)
                .map_err(|_| RowError::Failed)?;
            o.insert("kept_probs".into(), kept);
        }
        content.push(Value::Object(o));
    }
    Ok(content)
}

/// `bytes` as text, each byte of an incomplete or invalid UTF-8 sequence as U+FFFD.
///
/// Upstream: `validText` (logprobs.zig:127).
pub fn valid_text(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < bytes.len() {
        match std::str::from_utf8(&bytes[i..]) {
            Ok(rest) => {
                out.push_str(rest);
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(std::str::from_utf8(&bytes[i..i + valid]).unwrap_or(""));
                    i += valid;
                    continue;
                }
                out.push('\u{fffd}');
                i += 1;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// admit (logprobs.zig:15): the thinking marker's token, the budget.
    #[test]
    fn the_requests_admit_takes() {
        assert_eq!(admit(None, false, 0, 3), Ok(3));
        // Thinking on needs the end-of-thinking token
        assert_eq!(
            admit(None, true, 0, 3),
            Err("logprobs with thinking on need the template's end-of-thinking marker as one token".to_string())
        );
        assert_eq!(admit(Some(7), true, 0, 3), Ok(3));
        // A thinking budget refuses
        assert_eq!(
            admit(Some(7), true, 4, 3),
            Err("logprobs support nonstreamed chat without tools, stop strings, structured output or a thinking budget".to_string())
        );
    }
}
