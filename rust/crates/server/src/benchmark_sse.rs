//! One attempt's SSE lines: events, usage, telemetry, status and timings; server
//! text cleaned for a terminal.
//!
//! Port of `zig/src/server/benchmark_sse.zig` (543 lines).

use crate::benchmark_suite::{Drafts, ErrorCode, Sample, Status};
use crate::json_parse;
use serde_json::{Map, Value};

/// Upstream: `benchmark_sse.zig:9  pub const max_event`.
pub const MAX_EVENT: usize = 512 * 1024;
/// Upstream: `benchmark_sse.zig:10  pub const max_stream`.
pub const MAX_STREAM: usize = 8 * 1024 * 1024;

/// Upstream: `benchmark_sse.zig:12  pub const Failure`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    InvalidStream,
    ServerError,
    InvalidUsage,
    TruncatedStream,
    UnexpectedFinish,
    MissingUsage,
    EmptyOutput,
    TokenCountMismatch,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Failure::InvalidStream => "InvalidStream",
            Failure::ServerError => "ServerError",
            Failure::InvalidUsage => "InvalidUsage",
            Failure::TruncatedStream => "TruncatedStream",
            Failure::UnexpectedFinish => "UnexpectedFinish",
            Failure::MissingUsage => "MissingUsage",
            Failure::EmptyOutput => "EmptyOutput",
            Failure::TokenCountMismatch => "TokenCountMismatch",
        })
    }
}

impl std::error::Error for Failure {}

/// Upstream: `benchmark_sse.zig:14  pub fn code`.
pub fn code(f: Failure) -> ErrorCode {
    match f {
        Failure::InvalidStream => ErrorCode::InvalidStream,
        Failure::ServerError => ErrorCode::ServerError,
        Failure::InvalidUsage => ErrorCode::InvalidUsage,
        Failure::TruncatedStream => ErrorCode::TruncatedStream,
        Failure::UnexpectedFinish => ErrorCode::UnexpectedFinish,
        Failure::MissingUsage => ErrorCode::MissingUsage,
        Failure::EmptyOutput => ErrorCode::EmptyOutput,
        Failure::TokenCountMismatch => ErrorCode::TokenCountMismatch,
    }
}

/// SSE framing: ``data:`` lines joined until a blank line ends their event, each line and event at most ``max_event``.
///
/// Upstream: `benchmark_sse.zig:28  pub const Frames`.
#[derive(Clone, Debug, Default)]
pub struct Frames {
    data: Vec<u8>,
    lines: usize,
    bytes: usize,
}

impl Frames {
    /// One line with its newline: the event it ends, copied into ``a``, else null; other fields are skipped.
    ///
    /// Upstream: `benchmark_sse.zig:34  pub fn line`.
    pub fn line(&mut self, with_newline: &[u8]) -> Result<Option<Vec<u8>>, Failure> {
        let raw = trim_end_bytes(with_newline, b"\n");
        if raw.len() > MAX_EVENT {
            return Err(Failure::InvalidStream);
        }
        let text = trim_end_bytes(raw, b"\r");
        if std::str::from_utf8(text).is_err() {
            return Err(Failure::InvalidStream);
        }
        if text.is_empty() {
            let out = if self.lines > 0 {
                Some(self.data.clone())
            } else {
                None
            };
            self.data.clear();
            self.lines = 0;
            self.bytes = 0;
            return Ok(out);
        }
        if !text.starts_with(b"data:") {
            return Ok(None);
        }
        let mut value = &text[5..];
        if value.first() == Some(&b' ') {
            value = &value[1..];
        }
        if self.lines > 0 {
            self.data.push(b'\n');
        }
        self.data.extend_from_slice(value);
        self.lines += 1;
        self.bytes += raw.len();
        if self.bytes > MAX_EVENT {
            return Err(Failure::InvalidStream);
        }
        Ok(None)
    }
}

fn trim_end_bytes<'a>(mut s: &'a [u8], chars: &[u8]) -> &'a [u8] {
    while let Some(last) = s.last() {
        if chars.contains(last) {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

/// One attempt's stream state; ``arrived`` stamps are monotonic nanoseconds.
///
/// Upstream: `benchmark_sse.zig:60  pub const Stream`.
#[derive(Clone, Debug)]
pub struct Stream {
    frames: Frames,
    total: usize,
    first: Option<i128>,
    last: Option<i128>,
    deliveries: u32,
    usage: Option<Value>,
    speculative: Option<Value>,
    runtime: Map<String, Value>,
    done: bool,
    finished: bool,
    finish_reason: Option<Value>,
}

impl Default for Stream {
    fn default() -> Self {
        Stream {
            frames: Frames::default(),
            total: 0,
            first: None,
            last: None,
            deliveries: 0,
            usage: None,
            speculative: None,
            runtime: Map::new(),
            done: false,
            finished: false,
            finish_reason: None,
        }
    }
}

impl Stream {
    /// Upstream: `benchmark_sse.zig:72  pub fn init`.
    pub fn new() -> Stream {
        Stream::default()
    }

    /// One line with its newline, read at ``arrived``; true once ``[DONE]`` is seen.
    ///
    /// Upstream: `benchmark_sse.zig:77  pub fn line`.
    pub fn line(&mut self, with_newline: &[u8], arrived: i128) -> Result<bool, Failure> {
        self.total += with_newline.len();
        if self.total > MAX_STREAM {
            return Err(Failure::InvalidStream);
        }
        let Some(data) = self.frames.line(with_newline)? else {
            return Ok(false);
        };
        self.event(&data, arrived)
    }

    /// ``text`` is the event's own copy, which the parsed chunk may keep slices of.
    ///
    /// Upstream: `benchmark_sse.zig:85  fn event`.
    fn event(&mut self, text: &[u8], arrived: i128) -> Result<bool, Failure> {
        let trimmed = trim_bytes_matches(text, b" \t\n\r\x0b\x0c");
        if trimmed == b"[DONE]" {
            self.done = true;
            return Ok(true);
        }
        let chunk = json_parse::parse_text(text).map_err(|_| Failure::InvalidStream)?;
        if !chunk.is_object() {
            return Err(Failure::InvalidStream);
        }
        if crate::json::field(&chunk, "error").is_some() {
            return Err(Failure::ServerError);
        }
        if let Some(u) = chunk.get("usage") {
            if !u.is_object() {
                return Err(Failure::InvalidUsage);
            }
            self.usage = Some(u.clone());
        }
        if let Some(d) = chunk.get("speculative") {
            if d.is_object() {
                self.speculative = Some(d.clone());
            }
        }
        let reported = chunk.get("tensorfold").or_else(|| chunk.get("runtime"));
        if let Some(Value::Object(o)) = reported {
            for (k, v) in o {
                self.runtime.insert(k.clone(), v.clone());
            }
        }
        let empty = Value::Array(Vec::new());
        let choices = chunk.get("choices").unwrap_or(&empty);
        let Some(choices_arr) = choices.as_array() else {
            return Err(Failure::InvalidStream);
        };
        if choices_arr.len() > 1 {
            return Err(Failure::InvalidStream);
        }
        let mut has_text = false;
        for choice in choices_arr {
            if !choice.is_object() {
                return Err(Failure::InvalidStream);
            }
            if let Some(i) = choice.get("index") {
                if crate::json::float64(i).ok_or(Failure::InvalidStream)? != 0.0 {
                    return Err(Failure::InvalidStream);
                }
            }
            let null = Value::Null;
            let delta = choice.get("delta").unwrap_or(&null);
            if choice.get("delta").is_some() && !delta.is_object() {
                return Err(Failure::InvalidStream);
            }
            let pieces = [
                choice.get("text"),
                crate::json::get(delta, "content"),
                crate::json::get(delta, "reasoning_content"),
            ];
            for p in pieces.into_iter().flatten() {
                if !p.is_null() && !p.is_string() {
                    return Err(Failure::InvalidStream);
                }
            }
            has_text = pieces.into_iter().flatten().any(|x| {
                x.as_str().is_some_and(|s| !s.is_empty())
            });
            if self.finished && has_text {
                return Err(Failure::InvalidStream);
            }
            if let Some(reason) = crate::json::field(choice, "finish_reason") {
                if !reason.is_string() || self.finished {
                    return Err(Failure::InvalidStream);
                }
                self.finished = true;
                self.finish_reason = Some(reason.clone());
            }
        }
        if has_text {
            if self.first.is_none() {
                self.first = Some(arrived);
            }
            self.last = Some(arrived);
            self.deliveries += 1;
        }
        Ok(false)
    }

    /// The checks after the stream ends, in a fixed order; counts land in ``sample`` as they are read.
    ///
    /// Upstream: `benchmark_sse.zig:151  pub fn finish`.
    pub fn finish(&self, tokens: u64, sample: &mut Sample) -> Result<(), Failure> {
        if !self.done {
            return Err(Failure::TruncatedStream);
        }
        let reason = self
            .finish_reason
            .as_ref()
            .and_then(Value::as_str)
            .ok_or(Failure::UnexpectedFinish)?;
        if reason != "stop" && reason != "length" {
            return Err(Failure::UnexpectedFinish);
        }
        sample.finish_reason = Some(if reason == "stop" { "stop" } else { "length" }.into());
        let usage = self.usage.as_ref().ok_or(Failure::MissingUsage)?;
        let prompt = count(usage.get("prompt_tokens")).ok_or(Failure::InvalidUsage)?;
        let completion = count(usage.get("completion_tokens")).ok_or(Failure::InvalidUsage)?;
        sample.prompt_tokens = Some(prompt);
        sample.completion_tokens = Some(completion);
        let details = usage.get("prompt_tokens_details");
        let mut cached = if let Some(Value::Object(d)) = details {
            count(d.get("cached_tokens"))
        } else {
            None
        };
        if cached.is_none() {
            let v = self
                .runtime
                .get("cached_tokens")
                .or_else(|| self.runtime.get("cached"));
            cached = count(v);
        }
        if cached.is_some_and(|c| c > prompt) {
            return Err(Failure::InvalidUsage);
        }
        sample.cached_tokens = cached;
        if self.first.is_none() || completion == 0 {
            return Err(Failure::EmptyOutput);
        }
        if completion > tokens {
            return Err(Failure::TokenCountMismatch);
        }
        let natural_sample = sample.temperature > 0.0 && reason == "stop" && completion >= 128;
        if completion < tokens && !natural_sample {
            sample.status = Status::EarlyEos;
        } else if self.deliveries < 2 || self.last <= self.first {
            sample.status = Status::Unmeasured;
            sample.error_code = Some(ErrorCode::UnmeasuredDelivery);
        } else {
            sample.status = Status::Ok;
        }
        Ok(())
    }

    /// The times and telemetry every attempt keeps, failed ones included.
    ///
    /// Upstream: `benchmark_sse.zig:172  pub fn timings`.
    pub fn timings(&self, start: i128, end: i128, sample: &mut Sample) {
        sample.end_to_end_seconds = Some(seconds(end - start).max(0.0));
        sample.server_decode_tps = runtime_number(&self.runtime, "tokens_per_second", "decode_tps");
        sample.server_decode_seconds = runtime_number(&self.runtime, "decode_seconds", "decode_s");
        sample.prefill_seconds = runtime_number(&self.runtime, "prefill_seconds", "prefill_s");
        sample.token_sha = token_sha(self.runtime.get("token_sha"));
        sample.drafts = drafts(self.speculative.as_ref());
        if let Some(f) = self.first {
            sample.ttft_seconds = Some(seconds(f - start).max(0.0));
        }
        if self.deliveries >= 2 && self.last > self.first {
            if let (Some(last), Some(first)) = (self.last, self.first) {
                let span = seconds(last - first);
                sample.delivery_seconds = Some(span);
                if let Some(c) = sample.completion_tokens {
                    if c > 1 {
                        sample.delivery_tps = Some((c - 1) as f64 / span);
                    }
                }
            }
        }
    }
}

fn trim_bytes_matches<'a>(s: &'a [u8], chars: &[u8]) -> &'a [u8] {
    let mut start = 0;
    let mut end = s.len();
    while start < end && chars.contains(&s[start]) {
        start += 1;
    }
    while end > start && chars.contains(&s[end - 1]) {
        end -= 1;
    }
    &s[start..end]
}

/// Upstream: `benchmark_sse.zig:181  pub fn seconds`.
pub fn seconds(ns: i128) -> f64 {
    (ns as i64) as f64 / 1e9
}

/// A count: a non-negative JSON integer (bools are not).
///
/// Upstream: `benchmark_sse.zig:186  fn count`.
fn count(v: Option<&Value>) -> Option<u64> {
    match v? {
        Value::Number(n) => n.as_u64(),
        _ => None,
    }
}

/// The final chunk's speculative rounds, drafted and accepted; null unless all are counts and accepted <= drafted.
///
/// Upstream: `benchmark_sse.zig:193  fn drafts`.
fn drafts(v: Option<&Value>) -> Option<Drafts> {
    let d = v?;
    let out = Drafts {
        rounds: count(d.get("rounds"))?,
        drafted: count(d.get("drafted"))?,
        accepted: count(d.get("accepted"))?,
    };
    if out.accepted <= out.drafted {
        Some(out)
    } else {
        None
    }
}

/// ``key``, else ``fallback``, from the telemetry block: a finite non-negative number, else null.
///
/// Upstream: `benchmark_sse.zig:204  fn runtimeNumber`.
fn runtime_number(runtime: &Map<String, Value>, key: &str, fallback: &str) -> Option<f64> {
    let v = match runtime.get(key) {
        Some(v) => v,
        None => runtime.get(fallback)?,
    };
    let Value::Number(n) = v else {
        return None;
    };
    let f = n.as_f64()?;
    if f.is_finite() && f >= 0.0 {
        Some(f)
    } else {
        None
    }
}

/// Upstream: `benchmark_sse.zig:211  fn tokenSha`.
fn token_sha(v: Option<&Value>) -> Option<String> {
    let x = v?;
    let s = x.as_str()?;
    if s.len() != 12 && s.len() != 64 {
        return None;
    }
    if !s.bytes().all(|ch| ch.is_ascii_hexdigit()) {
        return None;
    }
    Some(s.to_ascii_lowercase())
}

/// The bytes one line of server text keeps on a terminal.
///
/// Upstream: `benchmark_sse.zig:219  pub const line_limit`.
pub const LINE_LIMIT: usize = 300;

/// A refused attempt's reason for the terminal, ``HTTP 400: message``; it never reaches a receipt.
///
/// Upstream: `benchmark_sse.zig:222  pub fn refusal`.
pub fn refusal(status: u16, body: &[u8]) -> String {
    refusal_redacted(status, body, &[])
}

/// Redact decoded JSON text or a plain body independently, before terminal truncation.
///
/// Upstream: `benchmark_sse.zig:227  pub fn refusalRedacted`.
pub fn refusal_redacted(status: u16, body: &[u8], secrets: &[&str]) -> String {
    let decoded = error_text(body);
    let text = clean_contained(&decoded, secrets, LINE_LIMIT)
        .unwrap_or_else(|| tensorfold_core::credential::WITHHELD.to_string());
    let candidate = if text.is_empty() {
        format!("HTTP {status}")
    } else {
        format!("HTTP {status}: {text}")
    };
    suppress(&candidate, secrets)
}

/// ``error.message``, ``error``, ``message`` or ``detail`` of a JSON body, else a plain body's first line; markup: "".
///
/// Upstream: `benchmark_sse.zig:238  fn errorText`.
fn error_text(body: &[u8]) -> String {
    if let Ok(v) = json_parse::parse(body) {
        let e = v.get("error");
        let candidates = [
            e.and_then(|x| x.get("message")),
            e,
            v.get("message"),
            v.get("detail"),
        ];
        for c in candidates.into_iter().flatten() {
            if let Some(s) = c.as_str() {
                return s.to_string();
            }
        }
        return String::new();
    }
    let text = body
        .iter()
        .position(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        .map(|i| &body[i..])
        .unwrap_or(&[]);
    if text.is_empty() || text[0] == b'<' {
        return String::new();
    }
    let end = text
        .iter()
        .position(|b| *b == b'\r' || *b == b'\n')
        .unwrap_or(text.len());
    String::from_utf8_lossy(&text[..end]).into_owned()
}

/// ``text`` without escape sequences, controls or broken UTF-8, then trimmed and cut to ``limit`` bytes.
///
/// Upstream: `benchmark_sse.zig:254  pub fn clean`.
pub fn clean(text: &str, limit: usize) -> String {
    limited(&sanitize_line(text), limit)
}

/// Upstream: `benchmark_sse.zig:258  pub const Sanitized`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sanitized {
    pub text: String,
    pub rest: String,
}

/// One line of server text without transformations that could reconstruct a credential after matching.
///
/// Upstream: `benchmark_sse.zig:261  pub fn sanitizeLine`.
pub fn sanitize_line(text: &str) -> String {
    sanitize_internal(text, false, false).text
}

/// One streamed delta; an incomplete UTF-8 or escape suffix stays pending in its original bytes.
///
/// Upstream: `benchmark_sse.zig:266  pub fn sanitizeStream`.
pub fn sanitize_stream(text: &str) -> Sanitized {
    sanitize_internal(text, true, true)
}

fn utf8_len(b: u8) -> usize {
    match b {
        0x00..=0x7f => 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => 0,
    }
}

fn sanitize_internal(text: &str, multiline: bool, streaming: bool) -> Sanitized {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0x1b {
            if streaming && escape_incomplete(bytes, i) {
                return Sanitized {
                    text: String::from_utf8_lossy(&out).into_owned(),
                    rest: String::from_utf8_lossy(&bytes[i..]).into_owned(),
                };
            }
            i = after_escape(bytes, i);
            continue;
        }
        let len = utf8_len(bytes[i]);
        if streaming && len > 0 && i + len > bytes.len() {
            return Sanitized {
                text: String::from_utf8_lossy(&out).into_owned(),
                rest: String::from_utf8_lossy(&bytes[i..]).into_owned(),
            };
        }
        let (cp, step) = if len > 0 && i + len <= bytes.len() {
            match std::str::from_utf8(&bytes[i..i + len]) {
                Ok(s) => (s.chars().next().map(u32::from).unwrap_or(0), len),
                Err(_) => (0, 1),
            }
        } else {
            (0, 1)
        };
        i += step;
        if cp == u32::from(b'\t') || cp == u32::from(b'\n') || cp == u32::from(b'\r') {
            if multiline {
                if cp != u32::from(b'\r') {
                    out.extend_from_slice(&bytes[i - step..i]);
                }
            } else {
                out.push(b' ');
            }
            continue;
        }
        if cp < 0x20 || (0x7f..0xa0).contains(&cp) {
            continue;
        }
        out.extend_from_slice(&bytes[i - step..i]);
    }
    Sanitized {
        text: String::from_utf8_lossy(&out).into_owned(),
        rest: String::new(),
    }
}

/// A byte limit applied only after sanitization and credential removal.
///
/// Upstream: `benchmark_sse.zig:296  fn limited`.
fn limited(text: &str, limit: usize) -> String {
    let mut out: Vec<u8> = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let len = utf8_len(bytes[i]);
        let len = if len == 0 { 1 } else { len };
        if len == 1 && bytes[i] >= 0x80 {
            // An invalid byte (should not occur after sanitize): skip it.
            i += 1;
            continue;
        }
        if out.len() + len > limit {
            out.extend_from_slice(b"...");
            break;
        }
        out.extend_from_slice(&bytes[i..(i + len).min(bytes.len())]);
        i += len;
    }
    String::from_utf8_lossy(&out).trim_matches(' ').to_string()
}

/// Sanitize, replace, check before limiting, then limit and check the exact final candidate.
///
/// Upstream: `benchmark_sse.zig:312  pub fn cleanContained`.
pub fn clean_contained(text: &str, secrets: &[&str], limit: usize) -> Option<String> {
    let replaced = redact(&sanitize_line(text), secrets);
    if tensorfold_core::credential::contains(replaced.as_bytes(), &secret_bytes(secrets)) {
        return None;
    }
    let candidate = limited(&replaced, limit);
    if tensorfold_core::credential::contains(candidate.as_bytes(), &secret_bytes(secrets)) {
        return None;
    }
    Some(candidate)
}

/// Sanitize and redact without truncating; null means consume and suppress the candidate.
///
/// Upstream: `benchmark_sse.zig:321  pub fn redactContained`.
pub fn redact_contained(text: &str, secrets: &[&str]) -> Option<String> {
    let candidate = redact(&sanitize_line(text), secrets);
    if tensorfold_core::credential::contains(candidate.as_bytes(), &secret_bytes(secrets)) {
        return None;
    }
    Some(candidate)
}

/// A generated candidate only when containment proves it safe; otherwise fixed non-derived withholding text.
///
/// Upstream: `benchmark_sse.zig:328  pub fn suppress`.
pub fn suppress(candidate: &str, secrets: &[&str]) -> String {
    if tensorfold_core::credential::contains(candidate.as_bytes(), &secret_bytes(secrets)) {
        tensorfold_core::credential::WITHHELD.to_string()
    } else {
        candidate.to_string()
    }
}

fn secret_bytes<'a>(secrets: &'a [&'a str]) -> Vec<&'a [u8]> {
    secrets.iter().map(|s| s.as_bytes()).collect()
}

/// Terminal/error text with credentials replaced, longest original span first at any encoding depth.
///
/// Upstream: `benchmark_sse.zig:333  pub fn redact`.
pub fn redact(text: &str, secrets: &[&str]) -> String {
    let bytes = text.as_bytes();
    let sb = secret_bytes(secrets);
    let mut matcher = tensorfold_core::credential::Matcher::new(bytes);
    let mut scan = 0usize;
    while scan < bytes.len() && matcher.secret_at(scan, &sb).consumed == 0 {
        scan += 1;
    }
    if scan == bytes.len() {
        return text.to_string();
    }
    let mut out: Vec<u8> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let found = matcher.secret_at(i, &sb);
        if found.consumed > 0 {
            out.extend_from_slice(b"[redacted]");
            i += found.consumed;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Upstream: `benchmark_sse.zig:354  pub const RedactedPiece`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RedactedPiece {
    pub text: String,
    pub rest: String,
}

/// One streamed piece: emit safe text and retain a suffix that may still become a credential.
///
/// Upstream: `benchmark_sse.zig:357  pub fn redactPiece`.
pub fn redact_piece(text: &str, secrets: &[&str]) -> RedactedPiece {
    let bytes = text.as_bytes();
    let sb = secret_bytes(secrets);
    let mut matcher = tensorfold_core::credential::Matcher::new(bytes);
    let mut out: Vec<u8> = Vec::new();
    let mut changed = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let found = matcher.secret_at(i, &sb);
        let rest = &bytes[i..];
        if found.consumed > 0 || found.hold {
            if !changed {
                out.extend_from_slice(&bytes[..i]);
                changed = true;
            }
            if found.hold {
                return RedactedPiece {
                    text: String::from_utf8_lossy(&out).into_owned(),
                    rest: String::from_utf8_lossy(rest).into_owned(),
                };
            }
            out.extend_from_slice(b"[redacted]");
            i += found.consumed;
            continue;
        }
        let prefix = tensorfold_core::credential::sensitive_prefix(rest, &sb);
        if prefix > 0 {
            if !changed {
                out.extend_from_slice(&bytes[..i]);
                changed = true;
            }
            i += prefix;
        } else {
            if changed {
                out.push(bytes[i]);
            }
            i += 1;
        }
    }
    RedactedPiece {
        text: if changed {
            String::from_utf8_lossy(&out).into_owned()
        } else {
            text.to_string()
        },
        rest: String::new(),
    }
}

/// The transformed stream's emit/rest result; unresolved bytes are never released.
///
/// Upstream: `benchmark_sse.zig:393  pub const ContainedPiece`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainedPiece {
    pub emit: Option<String>,
    pub rest: String,
}

/// Transformed streamed output: suppress complete keys and truncated prefixes, or hold a possible suffix.
///
/// Upstream: `benchmark_sse.zig:396  pub fn containedPiece`.
pub fn contained_piece(text: &str, secrets: &[&str]) -> ContainedPiece {
    let bytes = text.as_bytes();
    let sb = secret_bytes(secrets);
    let mut matcher = tensorfold_core::credential::Matcher::new(bytes);
    let mut out: Vec<u8> = Vec::new();
    let mut changed = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let found = matcher.secret_at(i, &sb);
        if found.consumed > 0 {
            return ContainedPiece {
                emit: None,
                rest: String::new(),
            };
        }
        if found.hold {
            return ContainedPiece {
                emit: Some(if changed {
                    String::from_utf8_lossy(&out).into_owned()
                } else {
                    String::from_utf8_lossy(&bytes[..i]).into_owned()
                }),
                rest: String::from_utf8_lossy(&bytes[i..]).into_owned(),
            };
        }
        let prefix = tensorfold_core::credential::sensitive_prefix(&bytes[i..], &sb);
        if prefix > 0 {
            if !changed {
                out.extend_from_slice(&bytes[..i]);
                changed = true;
            }
            i += prefix;
        } else {
            if changed {
                out.push(bytes[i]);
            }
            i += 1;
        }
    }
    ContainedPiece {
        emit: Some(if changed {
            String::from_utf8_lossy(&out).into_owned()
        } else {
            text.to_string()
        }),
        rest: String::new(),
    }
}

/// Whether an ESC sequence needs another byte before it can be removed safely.
///
/// Upstream: `benchmark_sse.zig:422  fn escapeIncomplete`.
fn escape_incomplete(text: &[u8], i: usize) -> bool {
    if i + 1 >= text.len() {
        return true;
    }
    if text[i + 1] != b'[' {
        return false;
    }
    let mut j = i + 2;
    while j < text.len() && text[j] < 0x40 {
        j += 1;
    }
    j == text.len()
}

/// Past the escape at ``i``: CSI through its final byte; otherwise ESC plus one ASCII byte, preserving Unicode.
///
/// Upstream: `benchmark_sse.zig:431  fn afterEscape`.
fn after_escape(text: &[u8], i: usize) -> usize {
    if i + 1 >= text.len() {
        return text.len();
    }
    if text[i + 1] != b'[' {
        return if text[i + 1] < 0x80 { i + 2 } else { i + 1 };
    }
    let mut j = i + 2;
    while j < text.len() && text[j] < 0x40 {
        j += 1;
    }
    if j < text.len() && text[j] >= 0x80 {
        return j;
    }
    (j + 1).min(text.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i128 = 1_000_000;

    fn play_at(bytes: &str, at_lines: &[i128], tokens: u64, temperature: f64) -> Sample {
        let mut sample = Sample::new("code", temperature, 0, 1234);
        let mut s = Stream::new();
        let mut failure: Option<ErrorCode> = None;
        let mut rest = bytes;
        let mut i = 0usize;
        while let Some(nl) = rest.find('\n') {
            let at = if i < at_lines.len() {
                at_lines[i]
            } else if !at_lines.is_empty() {
                at_lines[at_lines.len() - 1]
            } else {
                0
            };
            match s.line(&rest.as_bytes()[..nl + 1], at) {
                Ok(true) => break,
                Ok(false) => {}
                Err(f) => {
                    failure = Some(code(f));
                    break;
                }
            }
            rest = &rest[nl + 1..];
            i += 1;
        }
        if failure.is_none() {
            if let Err(f) = s.finish(tokens, &mut sample) {
                failure = Some(code(f));
            }
        }
        s.timings(0, 100 * MS, &mut sample);
        if let Some(c) = failure {
            sample.status = Status::Error;
            sample.error_code = Some(c);
        }
        sample
    }

    fn play(bytes: &str, at_lines: &[i128], tokens: u64) -> Sample {
        play_at(bytes, at_lines, tokens, 1.0)
    }

    const TEXT1: &str = "data: {\"choices\": [{\"index\": 0, \"text\": \"synthetic\"}]}\n\n";
    const TEXT2: &str = "data: {\"choices\": [{\"index\": 0, \"text\": \" output\"}]}\n\n";
    const FINAL: &str = "data: {\"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"length\"}], \"tensorfold\": {\"tokens_per_second\": 42.0, \"prefill_seconds\": 0.03, \"token_sha\": \"0123456789AB\"}}\n\n";
    const USAGE4: &str = "data: {\"choices\": [], \"usage\": {\"prompt_tokens\": 24, \"completion_tokens\": 4, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}\n\n";
    const DONE: &str = "data: [DONE]\n\n";
    const STAMPS: [i128; 5] = [10 * MS, 10 * MS, 30 * MS, 30 * MS, 40 * MS];

    /// Upstream: `benchmark_sse_test.zig:40  test "CRLF data lines of
    /// one event and a keepalive comment make one event"`.
    #[test]
    fn crlf_data_lines_of_one_event_and_a_keepalive_comment_make_one_event() {
        let mut s = Stream::new();
        let event = ": keepalive\r\n\r\ndata: {\"choices\": [{\"index\": 0,\r\ndata:  \"text\": \"x\"}]}\r\n\r\n";
        let mut rest = event;
        while let Some(nl) = rest.find('\n') {
            let _ = s.line(&rest.as_bytes()[..nl + 1], 5).unwrap();
            rest = &rest[nl + 1..];
        }
        assert_eq!(s.deliveries, 1);
    }

    /// Upstream: `benchmark_sse_test.zig:52  test "the finishing chunk's
    /// speculative counters reach the sample only when all three are counts
    /// and accepted fits drafted"`.
    #[test]
    fn the_finishing_chunks_speculative_counters_reach_the_sample_only_when_all_three_are_counts_and_accepted_fits_drafted() {
        let counted = "data: {\"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"length\"}], \"speculative\": {\"rounds\": 14, \"drafted\": 13, \"accepted\": 10, \"acceptance_rate\": 0.769}}\n\n";
        let got = play(&format!("{TEXT1}{TEXT2}{counted}{USAGE4}{DONE}"), &STAMPS, 4);
        assert_eq!(got.status, Status::Ok);
        assert_eq!(
            got.drafts,
            Some(Drafts {
                rounds: 14,
                drafted: 13,
                accepted: 10
            })
        );
        let no = play(&format!("{TEXT1}{TEXT2}{FINAL}{USAGE4}{DONE}"), &STAMPS, 4);
        assert!(no.drafts.is_none());
        for odd in [
            "{\"rounds\": 1, \"drafted\": 1, \"accepted\": 2}",
            "{\"rounds\": 1, \"drafted\": 2}",
            "{\"rounds\": -1, \"drafted\": 2, \"accepted\": 1}",
            "{\"rounds\": 1.5, \"drafted\": 2, \"accepted\": 1}",
            "[1, 2, 3]",
        ] {
            let chunk = format!("data: {{\"choices\": [{{\"index\": 0, \"delta\": {{}}, \"finish_reason\": \"length\"}}], \"speculative\": {odd}}}\n\n");
            let s = play(&format!("{TEXT1}{TEXT2}{chunk}{USAGE4}{DONE}"), &STAMPS, 4);
            assert!(s.drafts.is_none() && s.status == Status::Ok, "{odd}");
        }
    }

    /// Upstream: `benchmark_sse_test.zig:72  test "one stamp is
    /// unmeasured, two are ok, and missing telemetry stays null"`.
    #[test]
    fn one_stamp_is_unmeasured_two_are_ok_and_missing_telemetry_stays_null() {
        let all = format!("{TEXT1}{TEXT2}{FINAL}{USAGE4}{DONE}");
        let one = play(&all, &[], 4);
        assert_eq!(one.status, Status::Unmeasured);
        assert_eq!(one.error_code, Some(ErrorCode::UnmeasuredDelivery));
        assert!(one.delivery_tps.is_none() && one.server_decode_tps == Some(42.0));
        let ok = play(&all, &STAMPS, 4);
        assert_eq!(ok.status, Status::Ok);
        assert_eq!(ok.token_sha.as_deref(), Some("0123456789ab"));
        assert_eq!(ok.delivery_tps, Some(3.0 / ok.delivery_seconds.unwrap()));
        assert!(ok.server_decode_seconds.is_none() && ok.prefill_seconds == Some(0.03) && ok.ttft_seconds == Some(0.01));
        let bare = play(
            &format!("{TEXT1}{TEXT2}data: {{\"choices\": [{{\"index\": 0, \"finish_reason\": \"stop\"}}]}}\n\n{USAGE4}{DONE}"),
            &STAMPS,
            4,
        );
        assert!(bare.status == Status::Ok && bare.server_decode_tps.is_none() && bare.token_sha.is_none());
    }

    /// Upstream: `benchmark_sse_test.zig:94  test "usage and the stream end decide the error codes"`.
    #[test]
    fn usage_and_the_stream_end_decide_the_error_codes() {
        let cases = [
            (format!("{TEXT1}{TEXT2}{FINAL}{DONE}"), ErrorCode::MissingUsage),
            (format!("{TEXT1}{TEXT2}{FINAL}{USAGE4}"), ErrorCode::TruncatedStream),
            (format!("{TEXT1}{TEXT2}{FINAL}data: {{\"usage\": {{\"prompt_tokens\": 24, \"completion_tokens\": -1}}}}\n\n{DONE}"), ErrorCode::InvalidUsage),
            (format!("{TEXT1}{TEXT2}{FINAL}data: {{\"usage\": {{\"prompt_tokens\": 24, \"completion_tokens\": true}}}}\n\n{DONE}"), ErrorCode::InvalidUsage),
            (format!("{TEXT1}{TEXT2}{FINAL}data: {{\"usage\": {{\"prompt_tokens\": 24, \"completion_tokens\": 0}}}}\n\n{DONE}"), ErrorCode::EmptyOutput),
            (format!("{TEXT1}{TEXT2}{FINAL}data: {{\"usage\": {{\"prompt_tokens\": 24, \"completion_tokens\": 5}}}}\n\n{DONE}"), ErrorCode::TokenCountMismatch),
            (format!("{TEXT1}{TEXT2}{FINAL}data: {{\"usage\": {{\"prompt_tokens\": 2, \"completion_tokens\": 4, \"prompt_tokens_details\": {{\"cached_tokens\": 3}}}}}}\n\n{DONE}"), ErrorCode::InvalidUsage),
        ];
        for (bytes, want) in &cases {
            let s = play(bytes, &STAMPS, 4);
            assert_eq!(s.status, Status::Error);
            assert_eq!(s.error_code, Some(*want));
        }
        let mismatch = play(&cases[5].0, &STAMPS, 4);
        assert_eq!(mismatch.completion_tokens, Some(5));
        assert!(mismatch.delivery_tps.is_some());
    }

    /// Upstream: `benchmark_sse_test.zig:124  test "fewer tokens than
    /// asked is early_eos with a rate"`.
    #[test]
    fn fewer_tokens_than_asked_is_early_eos_with_a_rate() {
        let s = play(
            &format!("{TEXT1}{TEXT2}{FINAL}data: {{\"usage\": {{\"prompt_tokens\": 24, \"completion_tokens\": 2}}}}\n\n{DONE}"),
            &STAMPS,
            4,
        );
        assert!(s.status == Status::EarlyEos && s.error_code.is_none());
        assert!(s.delivery_tps.unwrap() > 0.0);
    }

    /// Upstream: `benchmark_sse_test.zig:137  test "server errors, bad
    /// JSON, a missing blank line and an empty reply keep fixed codes and no server text"`.
    #[test]
    fn server_errors_bad_json_a_missing_blank_line_and_an_empty_reply_keep_fixed_codes_and_no_server_text() {
        let cases: Vec<(String, ErrorCode)> = vec![
            (
                "data: {\"error\": {\"message\": \"private upstream URL must not escape\"}}\n\n".into(),
                ErrorCode::ServerError,
            ),
            ("data: {invalid JSON}\n\n".into(), ErrorCode::InvalidStream),
            ("data: [DONE]".into(), ErrorCode::TruncatedStream),
            (DONE.into(), ErrorCode::UnexpectedFinish),
            (
                "data: {\"choices\": [{\"delta\": {}, \"finish_reason\": \"stop\"}], \"usage\": {\"prompt_tokens\": 2, \"completion_tokens\": 4}}\n\n".to_string() + DONE,
                ErrorCode::EmptyOutput,
            ),
            (
                format!("{TEXT1}{TEXT2}data: {{\"choices\": [{{\"index\": 0, \"delta\": {{\"tool_calls\": []}}, \"finish_reason\": \"tool_calls\"}}]}}\n\n{USAGE4}{DONE}"),
                ErrorCode::UnexpectedFinish,
            ),
        ];
        for (bytes, want) in &cases {
            let s = play(bytes, &STAMPS, 4);
            assert_eq!(s.error_code, Some(*want));
            assert!(s.token_sha.is_none());
        }
    }

    /// Upstream: `benchmark_sse_test.zig:164  test "bad telemetry values
    /// are null, a null tensorfold block hides runtime, and hashes are lowercased"`.
    #[test]
    fn bad_telemetry_values_are_null_a_null_tensorfold_block_hides_runtime_and_hashes_are_lowercased() {
        let bad = "data: {\"choices\": [{\"index\": 0, \"finish_reason\": \"length\"}], \"tensorfold\": {\"token_sha\": \"synthetic output\", \"decode_s\": -1, \"decode_tps\": true, \"prefill_s\": \"0.1\"}}\n\n";
        let s = play(&format!("{TEXT1}{TEXT2}{bad}{USAGE4}{DONE}"), &STAMPS, 4);
        assert!(s.server_decode_tps.is_none() && s.server_decode_seconds.is_none() && s.prefill_seconds.is_none() && s.token_sha.is_none());
        let hidden = "data: {\"choices\": [{\"index\": 0, \"finish_reason\": \"length\"}], \"tensorfold\": null, \"runtime\": {\"decode_tps\": 9.0}}\n\n";
        let h = play(&format!("{TEXT1}{TEXT2}{hidden}{USAGE4}{DONE}"), &STAMPS, 4);
        assert!(h.status == Status::Ok && h.server_decode_tps.is_none());
        let old = "data: {\"choices\": [{\"index\": 0, \"finish_reason\": \"length\"}], \"runtime\": {\"decode_tps\": 9.0, \"decode_s\": 0.2, \"cached\": 0}}\n\n";
        let o = play(
            &format!("{TEXT1}{TEXT2}{old}data: {{\"usage\": {{\"prompt_tokens\": 24, \"completion_tokens\": 4}}}}\n\n{DONE}"),
            &STAMPS,
            4,
        );
        assert_eq!(o.server_decode_tps, Some(9.0));
        assert_eq!(o.server_decode_seconds, Some(0.2));
        assert_eq!(o.cached_tokens, Some(0));
    }

    /// Upstream: `benchmark_sse_test.zig:184  test "choice shapes and finish
    /// order are checked, and reasoning counts as delivery"`.
    #[test]
    fn choice_shapes_and_finish_order_are_checked_and_reasoning_counts_as_delivery() {
        let invalid: Vec<String> = vec![
            "data: {\"choices\": [{}, {}]}\n\n".into(),
            "data: {\"choices\": [{\"index\": 1, \"text\": \"x\"}]}\n\n".into(),
            "data: {\"choices\": [{\"index\": 0, \"delta\": null}]}\n\n".into(),
            "data: {\"choices\": [{\"index\": 0, \"text\": 3}]}\n\n".into(),
            "data: {\"choices\": null}\n\n".into(),
            "data: [1]\n\n".into(),
            format!("{FINAL}{TEXT1}"),
            format!("{FINAL}{FINAL}"),
        ];
        for bytes in &invalid {
            assert_eq!(play(bytes, &STAMPS, 4).error_code, Some(ErrorCode::InvalidStream), "{bytes}");
        }
        let reasoning = "data: {\"choices\": [{\"index\": 0.0, \"delta\": {\"reasoning_content\": \"r\"}}]}\n\n";
        let role = "data: {\"choices\": [{\"index\": false, \"delta\": {\"role\": \"assistant\"}}]}\n\n";
        let s = play(
            &format!("{role}{reasoning}{TEXT2}{FINAL}{USAGE4}{DONE}"),
            &[MS, MS, 10 * MS, 10 * MS, 30 * MS],
            4,
        );
        assert!(s.status == Status::Ok && s.ttft_seconds == Some(0.01));
    }

    /// Upstream: `benchmark_sse_test.zig:208  test "line, event, stream and
    /// UTF-8 limits give invalid_stream"`.
    #[test]
    fn line_event_stream_and_utf8_limits_give_invalid_stream() {
        let filler = "x".repeat(300 * 1024);
        let mut s = Stream::new();
        assert_eq!(
            s.line(format!("data: {filler}{filler}\n").as_bytes(), 0),
            Err(Failure::InvalidStream)
        );
        let mut s = Stream::new();
        let _ = s.line(format!("data: {filler}\n").as_bytes(), 0);
        assert_eq!(
            s.line(format!("data: {filler}\n").as_bytes(), 0),
            Err(Failure::InvalidStream)
        );
        let mut s = Stream::new();
        let comment = format!(":{filler}\n");
        let mut fed = 0usize;
        let mut over = None;
        while fed <= MAX_STREAM && over.is_none() {
            if let Err(e) = s.line(comment.as_bytes(), 0) {
                over = Some(e);
            }
            fed += comment.len();
        }
        assert_eq!(over, Some(Failure::InvalidStream));
        let mut s = Stream::new();
        assert_eq!(s.line(b"data: \xff\n", 0), Err(Failure::InvalidStream));
    }

    /// Upstream: `benchmark_sse_test.zig:235  test "the delivery rate is
    /// (completion - 1) / delivery_seconds in the same f64 the receipt holds"`.
    #[test]
    fn the_delivery_rate_is_completion_minus_one_over_delivery_seconds_in_the_same_f64_the_receipt_holds() {
        let s = play(
            &format!("{TEXT1}{TEXT2}{FINAL}{USAGE4}{DONE}"),
            &[3, 3, 2_123_456_792, 2_123_456_792],
            4,
        );
        assert_eq!(s.delivery_seconds, Some(2.123456789));
        assert_eq!(s.delivery_tps, Some(3.0 / 2.123456789));
    }

    /// Upstream: `benchmark_sse_test.zig:249  test "issue 969 v2: natural
    /// sampled stops at 128 qualify, short, greedy, length and empty do not"`.
    #[test]
    fn issue_969_v2_natural_sampled_stops_at_128_qualify_short_greedy_length_and_empty_do_not() {
        for (n, temp, reason, status) in [
            (127u32, 1.0, "stop", Status::EarlyEos),
            (128, 1.0, "stop", Status::Ok),
            (177, 1.0, "stop", Status::Ok),
            (128, 0.0, "stop", Status::EarlyEos),
            (177, 1.0, "length", Status::EarlyEos),
            (256, 0.0, "length", Status::Ok),
        ] {
            let body = format!(
                "data: {{\"choices\":[{{\"text\":\"a\"}}]}}\n\ndata: {{\"choices\":[{{\"text\":\"b\"}}]}}\n\ndata: {{\"choices\":[{{\"finish_reason\":\"{reason}\"}}],\"usage\":{{\"prompt_tokens\":24,\"completion_tokens\":{n}}}}}\n\ndata: [DONE]\n\n"
            );
            let sample = play_at(&body, &[0, 0, 100 * MS, 100 * MS], 256, temp);
            assert_eq!(sample.status, status);
            assert_eq!(sample.finish_reason.as_deref(), Some(reason));
            assert_eq!(sample.delivery_tps, Some((n - 1) as f64 / 0.1));
        }
        let empty = "data: {\"choices\":[{\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":24,\"completion_tokens\":177}}\n\ndata: [DONE]\n\n";
        let sample = play_at(empty, &[], 256, 1.0);
        assert_eq!(sample.error_code, Some(ErrorCode::EmptyOutput));
    }

    /// Upstream: `benchmark_sse.zig:440  test "chat CLI: KR69 streaming
    /// suppresses disambiguated raw and nested credential prefixes"`.
    #[test]
    fn chat_cli_kr69_streaming_suppresses_disambiguated_raw_and_nested_credential_prefixes() {
        for (input, expected) in [
            ("abcdX", "X"),
            ("abc%64X", "X"),
            ("abc%2564X", "X"),
            ("abc%6X", "abc%6X"),
            ("pre abcdX post", "pre X post"),
        ] {
            let got = redact_piece(input, &["abcde"]);
            assert_eq!(got.text, expected, "{input}");
            assert_eq!(got.rest, "");
        }
    }

    /// Upstream: `benchmark_sse.zig:458  test "chat CLI: KR69 transformed
    /// credential prefixes are not released by a suffix"`.
    #[test]
    fn chat_cli_kr69_transformed_credential_prefixes_are_not_released_by_a_suffix() {
        let checked = contained_piece("prefix-[redacted]X", &["prefix-[redacted]-suffix"]);
        assert_eq!(checked.emit.as_deref(), Some("X"));
        assert_eq!(checked.rest, "");
    }

    /// Upstream: `benchmark_sse.zig:467  test "chat CLI: KR69 whole raw,
    /// nested and mid-escape credential prefixes are suppressed"`.
    #[test]
    fn chat_cli_kr69_whole_raw_nested_and_mid_escape_credential_prefixes_are_suppressed() {
        let secrets = ["abcde"];
        for text in ["abcd", "pre abcdX post", "abc%64", "abc%2564X"] {
            assert_eq!(suppress(text, &secrets), tensorfold_core::credential::WITHHELD);
            assert!(redact_contained(text, &secrets).is_none());
            assert!(clean_contained(text, &secrets, 2000).is_none());
        }
        assert_eq!(suppress("safe continuation", &secrets), "safe continuation");
    }

    /// Upstream: `benchmark_sse.zig:480  test "chat CLI: KR71 raw and decoded
    /// prefixes fail closed at every terminal boundary"`.
    #[test]
    fn chat_cli_kr71_raw_and_decoded_prefixes_fail_closed_at_every_terminal_boundary() {
        let secrets = ["abcdefghi"];
        for (input, expected) in [
            ("abcdefX", "X"),
            ("%61%62%63%64%65%66X", "X"),
            ("%2561%2562%2563%2564%2565%2566X", "X"),
            ("abcde%6X", "X"),
            ("pre abcdefX post", "pre X post"),
        ] {
            assert_eq!(suppress(input, &secrets), tensorfold_core::credential::WITHHELD);
            assert!(redact_contained(input, &secrets).is_none());
            assert!(clean_contained(input, &secrets, 2000).is_none());
            let streamed = redact_piece(input, &secrets);
            assert_eq!(streamed.text, expected);
            assert_eq!(streamed.rest, "");
            let checked = contained_piece(input, &secrets);
            assert_eq!(checked.emit.as_deref(), Some(expected));
            assert_eq!(checked.rest, "");
        }
        for input in ["abc% safe", "abc%6X"] {
            assert_eq!(suppress(input, &secrets), input);
            assert_eq!(redact_contained(input, &secrets).as_deref(), Some(input));
            assert_eq!(clean_contained(input, &secrets, 2000).as_deref(), Some(input));
            assert_eq!(redact_piece(input, &secrets).text, input);
            assert_eq!(redact_piece(input, &secrets).rest, "");
            let checked = contained_piece(input, &secrets);
            assert_eq!(checked.emit.as_deref(), Some(input));
            assert_eq!(checked.rest, "");
        }
        assert_eq!(suppress("abcX", &secrets), "abcX");
        assert_eq!(redact_contained("abcX", &secrets).as_deref(), Some("abcX"));
        assert_eq!(contained_piece("abcX", &secrets).emit.as_deref(), Some("abcX"));
        assert_eq!(suppress("abc", &["abc"]), tensorfold_core::credential::WITHHELD);
        let mixed = ["%25abcde", "%aXcdef"];
        let mixed_input = "%25%61XY";
        assert_eq!(suppress(mixed_input, &mixed), tensorfold_core::credential::WITHHELD);
        let mixed_raw = redact_piece(mixed_input, &mixed);
        assert_eq!(mixed_raw.text, "XY");
        assert_eq!(mixed_raw.rest, "");
        let mixed_transformed = contained_piece(mixed_input, &mixed);
        assert_eq!(mixed_transformed.emit.as_deref(), Some("XY"));
        assert_eq!(mixed_transformed.rest, "");
        assert_eq!(suppress("example-model", &["example-key-1"]), tensorfold_core::credential::WITHHELD);
        assert_eq!(suppress("%2561%2562%2563", &["abc"]), tensorfold_core::credential::WITHHELD);
        assert_eq!(suppress("%61%62%63X", &secrets), "%61%62%63X");
        let below = contained_piece("%61%62%63X", &secrets);
        assert_eq!(below.emit.as_deref(), Some("%61%62%63X"));
        assert_eq!(below.rest, "");
    }

    /// Upstream: `benchmark_sse.zig:535  test "chat CLI: KR69 short
    /// coincidental credential openers leave safe text byte-identical"`.
    #[test]
    fn chat_cli_kr69_short_coincidental_credential_openers_leave_safe_text_byte_identical() {
        let secrets = ["example-key-1"];
        let streamed = redact_piece("Hello there!", &secrets);
        assert_eq!(streamed.text, "Hello there!");
        assert_eq!(streamed.rest, "");
    }
}
