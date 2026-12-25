//! `tensorfold log show`: one journaled request as it was sent (redactions
//! kept) and its reply decoded from base64.
//!
//! Port of `zig/src/cli/journal_show.zig` (183 lines).

use crate::journal_log::{self as log, Entry};
use serde_json::Value;
use std::io::Write;

/// Upstream: `journal_show.zig:9  pub fn entry`.
pub fn entry(out: &mut dyn Write, e: &Entry) -> std::io::Result<()> {
    write!(out, "id        {}\nstarted   ", e.id)?;
    log::stamp(out, e.started_at())?;
    out.write_all(b" UTC\n")?;
    write!(out, "route     {}\nmodel     {}\n", log::path_of(e), log::model_of(e))?;
    out.write_all(b"status    ")?;
    if let Some(f) = &e.finish {
        write!(
            out,
            "{} {}{}",
            log::int(f, "status").unwrap_or(0),
            log::str(f, "outcome").unwrap_or("finished"),
            if stream(f) { " (stream)" } else { "" }
        )?;
        if e.quarantined {
            out.write_all(b", quarantined")?;
        }
    } else if e.quarantined {
        out.write_all(b"quarantined: it was in flight when the server crashed")?;
    } else {
        out.write_all(b"in flight (no finish yet)")?;
    }
    out.write_all(b"\n")?;
    if let Some(f) = &e.finish {
        out.write_all(b"tokens    prompt ")?;
        log::opt_int(out, log::int(f, "prompt_tokens"))?;
        out.write_all(b", cached ")?;
        log::opt_int(out, log::int(f, "cached_tokens"))?;
        out.write_all(b", completion ")?;
        log::opt_int(out, log::int(f, "completion_tokens"))?;
        out.write_all(b"\ntimings   queue ")?;
        opt_ms(out, log::num(f, "queue_ms"))?;
        out.write_all(b", first token ")?;
        opt_ms(out, log::num(f, "ttft_ms"))?;
        out.write_all(b", decode ")?;
        if let Some(v) = log::num(f, "decode_tps") {
            writeln!(out, "{v:.1} tok/s")?;
        } else {
            out.write_all(b"-\n")?;
        }
    }
    out.write_all(b"\nrequest\n")?;
    request(out, e)?;
    out.write_all(b"\nreply\n")?;
    let Some(f) = &e.finish else {
        return out.write_all(b"  (none yet)\n");
    };
    if let Some(encoded) = log::str(f, "reply_base64") {
        let Some(bytes) = base64_decode(encoded) else {
            return out.write_all(b"  (its base64 is unreadable)\n");
        };
        return reply(out, &bytes, stream(f));
    }
    if f.get("kind").is_some() {
        return writeln!(
            out,
            "  not kept: {} bytes, sha256 {}, token sha256 {}",
            log::int(f, "reply_bytes").unwrap_or(0),
            log::str(f, "reply_sha256").unwrap_or("-"),
            log::str(f, "token_sha256").unwrap_or("-")
        );
    }
    reply_record(out, f)
}

/// A request-log reply record's own fields: reasoning, text, finish reason,
/// or a refusal's message.
fn reply_record(out: &mut dyn Write, f: &Value) -> std::io::Result<()> {
    const NAMES: [(&str, &str); 4] = [
        ("reasoning", "reasoning"),
        ("text", "text"),
        ("finish_reason", "finish reason"),
        ("error", "error"),
    ];
    let mut kept = false;
    for (key, label) in NAMES {
        if let Some(t) = log::str(f, key) {
            one(out, label, t)?;
            kept = true;
        }
    }
    if f.get("truncated").and_then(Value::as_bool) == Some(true) {
        out.write_all(b"  (its text was cut at the record's limit)\n")?;
        kept = true;
    }
    if !kept {
        out.write_all(b"  (nothing kept)\n")?;
    }
    Ok(())
}

fn one(out: &mut dyn Write, label: &str, value: &str) -> std::io::Result<()> {
    writeln!(out, "  {label}: {value}")
}

fn stream(f: &Value) -> bool {
    f.get("stream").and_then(Value::as_bool).unwrap_or(false)
}

/// The body as journaled: each message's role and text (other parts as JSON,
/// redactions kept), or the prompt.
fn request(out: &mut dyn Write, e: &Entry) -> std::io::Result<()> {
    let Some(s) = &e.start else {
        return out.write_all(b"  (its start record is not in the kept files)\n");
    };
    let Some(body) = e.body() else {
        return writeln!(
            out,
            "  not kept: {} bytes (too large for one record)",
            log::int(s, "body_bytes").unwrap_or(0)
        );
    };
    if !body.is_object() {
        return out.write_all(b"  (unreadable body)\n");
    }
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        for m in messages {
            if !m.is_object() {
                continue;
            }
            write!(out, "  [{}] ", log::str(m, "role").unwrap_or("?"))?;
            content(out, m.get("content").unwrap_or(&Value::Null))?;
            if let Some(calls) = m.get("tool_calls") {
                out.write_all(b" tool_calls ")?;
                write_json_value(out, calls)?;
            }
            out.write_all(b"\n")?;
        }
        return Ok(());
    }
    if let Some(prompt) = body.get("prompt") {
        out.write_all(b"  [prompt] ")?;
        content(out, prompt)?;
        return out.write_all(b"\n");
    }
    out.write_all(b"  ")?;
    write_json_value(out, body)?;
    out.write_all(b"\n")
}

fn content(out: &mut dyn Write, v: &Value) -> std::io::Result<()> {
    match v {
        Value::String(text) => out.write_all(text.as_bytes()),
        Value::Array(parts) => {
            for (i, p) in parts.iter().enumerate() {
                if i > 0 {
                    out.write_all(b" ")?;
                }
                if p.is_object() && log::str(p, "type") == Some("text") {
                    out.write_all(log::str(p, "text").unwrap_or("").as_bytes())?;
                } else {
                    write_json_value(out, p)?;
                }
            }
            Ok(())
        }
        Value::Null => Ok(()),
        other => write_json_value(out, other),
    }
}

fn write_json_value(out: &mut dyn Write, v: &Value) -> std::io::Result<()> {
    let text = serde_json::to_string(v).map_err(std::io::Error::other)?;
    out.write_all(text.as_bytes())
}

/// What the client read: a whole JSON body, or a stream's deltas joined.
#[derive(Default)]
struct Reply {
    text: String,
    reasoning: String,
    calls: Vec<Call>,
    finish: Option<String>,
    err: Option<String>,
}

#[derive(Default)]
struct Call {
    name: String,
    arguments: String,
}

fn reply(out: &mut dyn Write, bytes: &[u8], streamed: bool) -> std::io::Result<()> {
    let mut r = Reply::default();
    if streamed {
        let text = String::from_utf8_lossy(bytes);
        for frame in text.split("\n\n") {
            let Some(data) = frame.strip_prefix("data: ") else { continue };
            if data == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            take(&mut r, &v, true);
        }
    } else {
        let Ok(v) = serde_json::from_slice::<Value>(bytes) else {
            return writeln!(out, "  {} bytes that are not JSON", bytes.len());
        };
        take(&mut r, &v, false);
    }
    if let Some(m) = r.err {
        writeln!(out, "  error: {m}")?;
    }
    if !r.reasoning.is_empty() {
        writeln!(out, "  reasoning: {}", r.reasoning)?;
    }
    writeln!(out, "  text: {}", r.text)?;
    for c in &r.calls {
        writeln!(out, "  tool call: {}({})", c.name, c.arguments)?;
    }
    writeln!(out, "  finish reason: {}", r.finish.as_deref().unwrap_or("-"))
}

/// One reply body or stream event: the first choice's message or delta, text
/// for a completion.
fn take(r: &mut Reply, v: &Value, delta: bool) {
    if !v.is_object() {
        return;
    }
    if let Some(e) = v.get("error") {
        r.err = Some(if e.is_object() {
            log::str(e, "message").unwrap_or("?").to_string()
        } else {
            "?".to_string()
        });
    }
    let Some(choices) = v.get("choices").and_then(Value::as_array) else { return };
    let Some(c) = choices.first() else { return };
    if !c.is_object() {
        return;
    }
    if let Some(f) = log::str(c, "finish_reason") {
        r.finish = Some(f.to_string());
    }
    if let Some(t) = log::str(c, "text") {
        r.text.push_str(t);
    }
    let Some(m) = c.get(if delta { "delta" } else { "message" }) else { return };
    if !m.is_object() {
        return;
    }
    if let Some(t) = log::str(m, "content") {
        r.text.push_str(t);
    }
    if let Some(t) = log::str(m, "reasoning_content").or_else(|| log::str(m, "reasoning")) {
        r.reasoning.push_str(t);
    }
    let Some(calls) = m.get("tool_calls").and_then(Value::as_array) else { return };
    for (i, call) in calls.iter().enumerate() {
        if !call.is_object() {
            continue;
        }
        let at = match log::int(call, "index") {
            Some(n) => usize::try_from(n.max(0)).unwrap_or(i),
            None => i,
        };
        while r.calls.len() <= at {
            r.calls.push(Call::default());
        }
        let Some(fun) = call.get("function") else { continue };
        if !fun.is_object() {
            continue;
        }
        if let Some(n) = log::str(fun, "name") {
            r.calls[at].name.push_str(n);
        }
        if let Some(x) = log::str(fun, "arguments") {
            r.calls[at].arguments.push_str(x);
        }
    }
}

fn opt_ms(out: &mut dyn Write, v: Option<f64>) -> std::io::Result<()> {
    if let Some(n) = v {
        write!(out, "{n:.1} ms")
    } else {
        out.write_all(b"-")
    }
}

/// Standard-alphabet base64 with padding, strict like Zig's decoder.
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (i, chunk) in bytes.chunks(4).enumerate() {
        let last = i + 1 == bytes.len() / 4;
        let pad = chunk.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 2 || (pad > 0 && !last) {
            return None;
        }
        let mut bits: u32 = 0;
        for &b in &chunk[..4 - pad] {
            bits = (bits << 6) | u32::from(val(b)?);
        }
        match pad {
            0 => {
                out.push((bits >> 16) as u8);
                out.push((bits >> 8) as u8);
                out.push(bits as u8);
            }
            1 => {
                if bits & 0x3 != 0 {
                    return None;
                }
                out.push((bits >> 10) as u8);
                out.push((bits >> 2) as u8);
            }
            2 => {
                if bits & 0xf != 0 {
                    return None;
                }
                out.push((bits >> 4) as u8);
            }
            _ => {}
        }
    }
    Some(out)
}
