//! One streamed request per attempt with a deadline and Ctrl-C, and the warm-up
//! and repeat order of a run.
//!
//! Port of `zig/src/server/benchmark_stream.zig` (492 lines). The Zig client uses
//! the upstream HTTP stack; this port speaks plain HTTP/1.1 over a loopback
//! socket, matching the fake-server walks. HTTPS returns a network failure
//! (documented gap: the server crate carries no TLS client dependency).

use crate::benchmark_sse;
use crate::benchmark_suite::{
    self, ErrorCode, Fixture, Sample, Status, FIXTURES, ID, SEED_BASE,
};
use crate::json_parse;
use serde_json::{Map, Value};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

/// Upstream: `benchmark_stream.zig:9  pub const user_agent`.
pub const USER_AGENT: &str = "TensorFold-benchmark/1";
/// A 512 KiB line plus its line break fits, so the line limits are checked here, not by the reader.
#[allow(dead_code)]
const READ_BUFFER: usize = 576 << 10;

/// Upstream: `benchmark_stream.zig:13  pub const Target`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Target {
    pub base: String,
    pub served: String,
    pub thinking_switch: Option<bool>,
    pub thinking_applicable: Option<bool>,
}

/// Upstream: `benchmark_stream.zig:14  pub const Opts`.
#[derive(Clone, Debug, PartialEq)]
pub struct Opts {
    pub tokens: u32,
    pub reps: u32,
    pub temperatures: Vec<f64>,
    pub serial: bool,
    pub timeout_s: f64,
    pub chat_only: bool,
}

/// Upstream: `benchmark_stream.zig:16  pub const Progress` (the callbacks own their callers' state).
pub type CallFn<'a> = &'a mut dyn FnMut(&Sample);
/// The refusal-reason callback.
pub type SaidFn<'a> = &'a mut dyn FnMut(&Sample, &str);

/// The progress callbacks.
pub struct Progress<'a> {
    pub call: CallFn<'a>,
    pub said: Option<SaidFn<'a>>,
}

/// An http(s) URL split as ``urlsplit`` reads it, with no credentials, query or fragment.
///
/// Upstream: `benchmark_stream.zig:19  pub const Url`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Url {
    pub scheme: String,
    pub authority: String,
    pub host: String,
    pub path: String,
}

/// Upstream: `benchmark_stream.zig:21  pub fn splitUrl`.
pub fn split_url(text: &str) -> Option<Url> {
    let (scheme, after_scheme) = text.split_once("://")?;
    if scheme.is_empty()
        || !scheme.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
    {
        return None;
    }
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return None;
    }
    let end_authority = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..end_authority];
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    let rest = &after_scheme[end_authority..];
    let path_end = rest.find(['?', '#']).unwrap_or(rest.len());
    let path = &rest[..path_end];
    let tail = &rest[path_end..];
    if let Some(q) = tail.find('?') {
        let after_q = &tail[q + 1..];
        let query = after_q.split('#').next().unwrap_or(after_q);
        if !query.is_empty() {
            return None;
        }
    }
    if let Some(f) = tail.find('#') {
        if !tail[f + 1..].is_empty() {
            return None;
        }
    }
    let host = if let Some(rest_host) = authority.strip_prefix('[') {
        let close = rest_host.find(']')?;
        &rest_host[..close]
    } else {
        authority.split(':').next().unwrap_or(authority)
    };
    if host.is_empty() {
        return None;
    }
    Some(Url {
        scheme: scheme.to_string(),
        authority: authority.to_string(),
        host: host.to_string(),
        path: path.to_string(),
    })
}

/// The route for ``base``: ``/v1`` added unless the path ends with it, then the chat or completion route.
///
/// Upstream: `benchmark_stream.zig:36  pub fn endpoint`.
pub fn endpoint(base: &str, chat: bool, problem: &mut String) -> Option<String> {
    let Some(u) = split_url(base) else {
        *problem = "Server must be an http or https URL without credentials, query or fragment".into();
        return None;
    };
    let path = u.path.trim_end_matches('/');
    let v1 = if path.ends_with("/v1") { "" } else { "/v1" };
    let scheme = u.scheme.to_ascii_lowercase();
    Some(format!(
        "{scheme}://{}{path}{v1}{}",
        u.authority,
        if chat { "/chat/completions" } else { "/completions" }
    ))
}

/// The request body in its fixed key order, written with ``json.dumps`` defaults.
///
/// Upstream: `benchmark_stream.zig:48  pub fn body`.
pub fn body(
    served: &str,
    f: Fixture,
    tokens: u32,
    t: f64,
    seed: u32,
    serial: bool,
) -> Vec<u8> {
    body_mode(served, f, tokens, t, seed, serial, None, None)
}

#[allow(clippy::too_many_arguments)]
fn body_mode(
    served: &str,
    f: Fixture,
    tokens: u32,
    t: f64,
    seed: u32,
    serial: bool,
    thinking_switch: Option<bool>,
    thinking_applicable: Option<bool>,
) -> Vec<u8> {
    let mut o = Map::new();
    o.insert("model".into(), Value::String(served.into()));
    o.insert("max_tokens".into(), Value::from(tokens));
    o.insert(
        "temperature".into(),
        Value::Number(serde_json::Number::from_f64(t).unwrap_or_else(|| 0.into())),
    );
    o.insert("seed".into(), Value::from(seed));
    o.insert("stream".into(), Value::Bool(true));
    let mut so = Map::new();
    so.insert("include_usage".into(), Value::Bool(true));
    o.insert("stream_options".into(), Value::Object(so));
    // the protocol names every draw setting: a served default (the instruct set's presence_penalty 1.5) shapes none
    for key in ["presence_penalty", "frequency_penalty"] {
        o.insert(
            key.into(),
            Value::Number(serde_json::Number::from_f64(0.0).unwrap_or_else(|| 0.into())),
        );
    }
    if t > 0.0 {
        o.insert("top_k".into(), Value::from(20u64));
        o.insert(
            "top_p".into(),
            Value::Number(serde_json::Number::from_f64(0.95).unwrap_or_else(|| 0.into())),
        );
    }
    if serial {
        o.insert("draft".into(), Value::Bool(false));
    }
    if f.chat {
        let mut m = Map::new();
        m.insert("role".into(), Value::String("user".into()));
        m.insert("content".into(), Value::String(f.prompt.into()));
        o.insert("messages".into(), Value::Array(vec![Value::Object(m)]));
        if thinking_switch != Some(false) && thinking_applicable != Some(false) {
            let mut kw = Map::new();
            kw.insert("enable_thinking".into(), Value::Bool(false));
            o.insert("chat_template_kwargs".into(), Value::Object(kw));
        }
    } else {
        o.insert("prompt".into(), Value::String(f.prompt.into()));
    }
    crate::json::stringify(&Value::Object(o), &crate::json_write::Options::default()).into_bytes()
}

/// Upstream: `benchmark_stream.zig:86  pub fn now`.
pub fn now() -> i128 {
    crate::clock::now_ns()
}

/// Upstream: `benchmark_stream.zig:90  pub fn deadlineAfter`.
pub fn deadline_after(seconds: f64) -> i128 {
    now() + nanoseconds(seconds)
}

/// Seconds as nanoseconds through i64, so no 128-bit float conversion is linked.
///
/// Upstream: `benchmark_stream.zig:95  pub fn nanoseconds`.
pub fn nanoseconds(seconds: f64) -> i128 {
    let clamped = if seconds.is_nan() {
        0.0
    } else {
        seconds.clamp(0.0, 1e7)
    };
    (clamped * 1e9) as i64 as i128
}

/// Upstream: `benchmark_stream.zig:99  pub const Ended`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    Finished,
    Deadline,
    Stopped,
    Unavailable,
}

/// A ``text/event-stream`` reply, parameters aside.
///
/// Upstream: `benchmark_stream.zig:279  pub fn eventStream`.
pub fn event_stream(content_type: Option<&str>) -> bool {
    let Some(t) = content_type else {
        return false;
    };
    let media = t
        .split(';')
        .next()
        .unwrap_or(t)
        .trim_matches(|c| c == ' ' || c == '\t');
    media.eq_ignore_ascii_case("text/event-stream")
}

/// One request as one sample: failures keep a fixed code, never server text; ``said`` gets a refusal's reason.
///
/// Upstream: `benchmark_stream.zig:286  pub fn attempt`.
pub fn attempt(
    t: &Target,
    o: &Opts,
    f: Fixture,
    temperature: f64,
    seed: u32,
    repeat: i32,
    mut said: Option<&mut String>,
) -> Sample {
    let request = benchmark_suite::request_fixture(ID, f, o.chat_only);
    let mut sample = Sample::new(f.id, temperature, repeat, seed);
    sample.route = Some(benchmark_suite::route(request).to_string());
    if let Some(out) = said.as_deref_mut() {
        out.clear();
    }
    if stop_requested() {
        sample.error_code = Some(ErrorCode::Cancelled);
        sample.end_to_end_seconds = Some(0.0);
        return sample;
    }
    let start = now();
    let deadline = start + nanoseconds(o.timeout_s);
    let mut problem = String::new();
    let Some(url) = endpoint(&t.base, request.chat, &mut problem) else {
        sample.error_code = Some(ErrorCode::ConnectionError);
        sample.end_to_end_seconds = Some(0.0);
        return sample;
    };
    let request_body = body_mode(
        &t.served,
        request,
        o.tokens,
        temperature,
        seed,
        o.serial,
        t.thinking_switch,
        t.thinking_applicable,
    );
    let headers = vec![
        ("Content-Type".to_string(), "application/json".to_string()),
        ("Accept".to_string(), "text/event-stream".to_string()),
        ("Accept-Encoding".to_string(), "identity".to_string()),
        ("User-Agent".to_string(), USER_AGENT.to_string()),
    ];
    let mut stream_state = benchmark_sse::Stream::new();
    let mut failure: Option<ErrorCode> = None;
    let mut status = 0u16;
    let mut refused: Vec<u8> = Vec::new();
    let mut decided = false;
    let mut completed = false;
    let mut end = now();
    let mut timed_out = false;
    let mut stopped = false;

    match open_http("POST", &url, &headers, Some(&request_body), deadline) {
        Err(OpenError::Stopped) => stopped = true,
        Err(OpenError::Timeout) => timed_out = true,
        Err(OpenError::Connection) => {
            failure = Some(ErrorCode::ConnectionError);
        }
        Ok(mut resp) => {
            if !(200..300).contains(&resp.status) {
                failure = Some(ErrorCode::HttpError);
                status = resp.status;
                decided = true;
                end = now();
                let refusal_deadline = (now() + nanoseconds(0.1)).min(deadline);
                let body = read_refusal_body(
                    &mut resp,
                    refusal_deadline,
                    false,
                );
                if stop_requested() {
                    stopped = true;
                    failure = None;
                } else if body.complete || body.timeout {
                    if body.complete {
                        refused = body.bytes;
                    }
                } else {
                    refused = body.bytes;
                }
            } else if !event_stream(resp.content_type.as_deref()) {
                failure = Some(ErrorCode::InvalidStream);
                end = now();
            } else {
                let mut reader = ResponseReader::new(resp, deadline, true);
                loop {
                    match reader.next_line() {
                        Ok(Some((raw, arrived))) => {
                            match stream_state.line(&raw, arrived) {
                                Ok(true) => break,
                                Ok(false) => {}
                                Err(f) => {
                                    failure = Some(benchmark_sse::code(f));
                                    break;
                                }
                            }
                        }
                        Ok(None) => {
                            if reader.truncated {
                                failure = Some(ErrorCode::TruncatedStream);
                            }
                            break;
                        }
                        Err(ReadError::Stopped) => {
                            stopped = true;
                            break;
                        }
                        Err(ReadError::Timeout) => {
                            timed_out = true;
                            break;
                        }
                        Err(ReadError::Truncated) => {
                            failure = Some(ErrorCode::TruncatedStream);
                            break;
                        }
                        Err(ReadError::Connection) => {
                            failure = Some(ErrorCode::ConnectionError);
                            break;
                        }
                        Err(ReadError::TooLarge) => {
                            failure = Some(ErrorCode::InvalidStream);
                            break;
                        }
                    }
                }
                end = now();
                if failure.is_none() && !stopped && !timed_out {
                    completed = true;
                    if let Err(f) = stream_state.finish(u64::from(o.tokens), &mut sample) {
                        failure = Some(benchmark_sse::code(f));
                    }
                }
            }
        }
    }
    if completed || failure.is_some() || decided {
        // timings are kept for every finished exchange
        stream_state.timings(start, end, &mut sample);
    } else {
        stream_state.timings(start, if end == start { now() } else { end }, &mut sample);
    }
    let final_failure = if completed {
        failure
    } else if stopped || stop_requested() {
        Some(ErrorCode::Cancelled)
    } else if timed_out && !decided {
        Some(ErrorCode::Timeout)
    } else {
        failure.or(Some(ErrorCode::ConnectionError))
    };
    if let Some(c) = final_failure {
        sample.status = Status::Error;
        sample.error_code = Some(c);
    }
    if let Some(c) = final_failure {
        if c == ErrorCode::HttpError {
            if let Some(out) = said.take() {
                *out = benchmark_sse::refusal(status, &refused);
            }
        }
    }
    sample
}

/// The run order: per temperature and fixture, a warm-up kept only when it failed, then the repeats.
///
/// Upstream: `benchmark_stream.zig:327  pub fn run`.
pub fn run(t: &Target, o: &Opts, mut progress: Option<&mut Progress<'_>>) -> Vec<Sample> {
    let mut samples: Vec<Sample> = Vec::new();
    let mut said = String::new();
    for temp in &o.temperatures {
        for f in FIXTURES {
            let warm = attempt(t, o, f, *temp, SEED_BASE, -1, Some(&mut said));
            tell(&mut progress, &warm, &said);
            if warm.status == Status::Error {
                let cancelled = warm.error_code == Some(ErrorCode::Cancelled);
                samples.push(warm);
                if cancelled {
                    return samples;
                }
            }
            for r in 0..o.reps {
                let s = attempt(
                    t,
                    o,
                    f,
                    *temp,
                    SEED_BASE.wrapping_add(r),
                    r as i32,
                    Some(&mut said),
                );
                let cancelled = s.error_code == Some(ErrorCode::Cancelled);
                samples.push(s);
                tell(&mut progress, &samples[samples.len() - 1], &said);
                if cancelled {
                    return samples;
                }
            }
        }
    }
    samples
}

fn tell(progress: &mut Option<&mut Progress<'_>>, s: &Sample, said: &str) {
    let Some(p) = progress.as_deref_mut() else {
        return;
    };
    (p.call)(s);
    if !said.is_empty() {
        if let Some(f) = p.said.as_deref_mut() {
            f(s, said);
        }
    }
}

/// A whole small exchange for the JSON routes: readiness probes, the receiver and the public-checkpoint check.
///
/// Upstream: `benchmark_stream.zig:357  pub const Fetch`.
#[derive(Clone, Debug)]
pub struct Fetch<'a> {
    pub method: &'a str,
    pub url: &'a str,
    pub body: Option<&'a [u8]>,
    pub token: Option<&'a str>,
    pub legacy_key: bool,
    pub limit: usize,
    pub timeout_s: f64,
    pub agent: &'a str,
}

impl<'a> Fetch<'a> {
    pub fn get(url: &'a str, limit: usize, timeout_s: f64) -> Fetch<'a> {
        Fetch {
            method: "GET",
            url,
            body: None,
            token: None,
            legacy_key: false,
            limit,
            timeout_s,
            agent: USER_AGENT,
        }
    }
}

/// Upstream: `benchmark_stream.zig:368  pub const Fetched`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchFailed {
    None,
    Network,
    TooLarge,
    Stopped,
    Deadline,
}

/// Upstream: `benchmark_stream.zig:368  pub const Fetched`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fetched {
    pub status: u16,
    pub json_type: bool,
    pub body: Vec<u8>,
    pub failed: FetchFailed,
}

/// Latin-1 uses Python's header bytes; other legacy UTF-8 keeps main's bytes, with C0 and DEL excluded.
///
/// Upstream: `benchmark_stream.zig:376  pub fn rawHeader`.
pub fn raw_header(token: &str) -> Option<Vec<u8>> {
    const PREFIX: &[u8] = b"Bearer ";
    if PREFIX.len() + token.len() > 300 {
        return None;
    }
    let mut latin1: Vec<u8> = Vec::with_capacity(PREFIX.len() + token.len());
    for ch in token.chars() {
        let cp = ch as u32;
        if cp < 0x20 || cp == 0x7f {
            return None;
        }
        if cp > 0xff || (0x7f..=0x9f).contains(&cp) {
            let mut out = PREFIX.to_vec();
            out.extend_from_slice(token.as_bytes());
            return Some(out);
        }
        latin1.push(cp as u8);
    }
    let mut out = PREFIX.to_vec();
    out.extend_from_slice(&latin1);
    Some(out)
}

/// Legacy callers send the exact original key bytes, as main's Bearer concatenation did.
///
/// Upstream: `benchmark_stream.zig:400  pub fn legacyHeader`.
pub fn legacy_header(token: &str) -> Option<Vec<u8>> {
    if b"Bearer ".len() + token.len() > 300 {
        return None;
    }
    let mut out = b"Bearer ".to_vec();
    out.extend_from_slice(token.as_bytes());
    Some(out)
}

/// Only the selected model's consistent explicit boolean is a known thinking switch.
///
/// Upstream: `benchmark_stream.zig:460  pub fn thinkingSwitch`.
pub fn thinking_switch(document: &Value, model: &str) -> Option<bool> {
    capability(document, model, "thinking_switch")
}

fn capability(document: &Value, model: &str, field: &str) -> Option<bool> {
    let data = document.get("data")?;
    let entries = data.as_array()?;
    let mut found: Option<bool> = None;
    for entry in entries {
        if crate::json::str_field(entry, "id").unwrap_or("") != model {
            continue;
        }
        let caps = entry.get("capabilities")?;
        let bit = caps.get(field)?;
        let Value::Bool(b) = bit else {
            return None;
        };
        if let Some(previous) = found {
            if previous != *b {
                return None;
            }
        }
        found = Some(*b);
    }
    found
}

/// Upstream: `benchmark_stream.zig:479  pub const Thinking`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Thinking {
    pub switchable: Option<bool>,
    pub applicable: Option<bool>,
}

/// One bounded discovery before a benchmark; an unavailable or old server remains unknown.
///
/// Upstream: `benchmark_stream.zig:482  pub fn discoverThinking`.
pub fn discover_thinking(target: &Target) -> Thinking {
    let mut base = target.base.trim_end_matches('/');
    let suffix = if base.ends_with("/v1") { "" } else { "/v1" };
    let url = format!("{base}{suffix}/models");
    base = "";
    let _ = base;
    let response = fetch(&Fetch::get(&url, 1 << 20, 5.0));
    if response.failed != FetchFailed::None || response.status != 200 {
        return Thinking::default();
    }
    let Ok(parsed) = json_parse::parse(&response.body) else {
        return Thinking::default();
    };
    Thinking {
        switchable: thinking_switch(&parsed, &target.served),
        applicable: capability(&parsed, &target.served, "thinking_applicable"),
    }
}

/// One ``Fetch`` under its deadline; a body over ``limit`` bytes is ``too_large``.
///
/// Upstream: `benchmark_stream.zig:449  pub fn fetch`.
pub fn fetch(f: &Fetch) -> Fetched {
    let deadline = deadline_after(f.timeout_s);
    let mut headers = vec![
        ("Accept".to_string(), "application/json".to_string()),
        ("Accept-Encoding".to_string(), "identity".to_string()),
        ("User-Agent".to_string(), f.agent.to_string()),
    ];
    if f.body.is_some() {
        headers.push(("Content-Type".to_string(), "application/json".to_string()));
    }
    if let Some(token) = f.token {
        let header = if f.legacy_key {
            legacy_header(token)
        } else {
            raw_header(token)
        };
        let Some(header) = header else {
            return Fetched {
                status: 0,
                json_type: false,
                body: Vec::new(),
                failed: FetchFailed::Network,
            };
        };
        // Header bytes are sent as received (Latin-1 or legacy UTF-8).
        let mut hv = Vec::with_capacity(7 + header.len());
        hv.extend_from_slice(&header);
        headers.push(("Authorization".to_string(), unsafe_bytes_header(hv)));
    }
    if stop_requested() {
        return Fetched {
            status: 0,
            json_type: false,
            body: Vec::new(),
            failed: FetchFailed::Stopped,
        };
    }
    match open_http(f.method, f.url, &headers, f.body, deadline) {
        Err(OpenError::Stopped) => Fetched {
            status: 0,
            json_type: false,
            body: Vec::new(),
            failed: FetchFailed::Stopped,
        },
        Err(OpenError::Timeout) => Fetched {
            status: 0,
            json_type: false,
            body: Vec::new(),
            failed: FetchFailed::Deadline,
        },
        Err(OpenError::Connection) => Fetched {
            status: 0,
            json_type: false,
            body: Vec::new(),
            failed: FetchFailed::Network,
        },
        Ok(resp) => {
            let status = resp.status;
            let json_type = resp
                .content_type
                .as_deref()
                .is_some_and(|ct| ct.contains("application/json"));
            if !(200..300).contains(&status) {
                return Fetched {
                    status,
                    json_type,
                    body: Vec::new(),
                    failed: FetchFailed::None,
                };
            }
            let mut reader = ResponseReader::new(resp, deadline, true);
            match reader.read_all(f.limit) {
                Ok(body) => Fetched {
                    status,
                    json_type,
                    body,
                    failed: FetchFailed::None,
                },
                Err(ReadError::TooLarge) => Fetched {
                    status,
                    json_type,
                    body: Vec::new(),
                    failed: FetchFailed::TooLarge,
                },
                Err(ReadError::Stopped) => Fetched {
                    status: 0,
                    json_type: false,
                    body: Vec::new(),
                    failed: FetchFailed::Stopped,
                },
                Err(ReadError::Timeout) => Fetched {
                    status: 0,
                    json_type: false,
                    body: Vec::new(),
                    failed: FetchFailed::Deadline,
                },
                Err(_) => Fetched {
                    status: 0,
                    json_type: false,
                    body: Vec::new(),
                    failed: FetchFailed::Network,
                },
            }
        }
    }
}

/// Header values are bytes on the wire; store them lossily as text for the HTTP writer.
fn unsafe_bytes_header(bytes: Vec<u8>) -> String {
    // Preserve each byte as a char so `write` writes the original byte back.
    let mut out = String::with_capacity(bytes.len());
    for b in bytes {
        out.push(b as char);
    }
    out
}

fn header_wire_bytes(s: &str) -> Vec<u8> {
    s.chars().map(|c| c as u32 as u8).collect()
}

// ---------------------------------------------------------------------------
// Minimal HTTP/1.1 over a socket (the server crate has no HTTP client crate).
// ---------------------------------------------------------------------------

pub(crate) struct RawResponse {
    pub(crate) status: u16,
    pub(crate) content_type: Option<String>,
    pub(crate) content_length: Option<usize>,
    pub(crate) transfer_chunked: bool,
    pub(crate) stream: TcpStream,
    pub(crate) leftover: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpenError {
    Connection,
    Timeout,
    Stopped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadError {
    Connection,
    Timeout,
    Stopped,
    Truncated,
    TooLarge,
}

pub(crate) fn stop_requested() -> bool {
    crate::benchmark_stop::requested().is_some()
}

fn remaining_ms(deadline: i128) -> Option<u64> {
    let left = deadline - now();
    if left <= 0 {
        None
    } else {
        Some(((left / 1_000_000) as u64).clamp(1, 86_400_000))
    }
}

fn connect_stream(authority: &str, deadline: i128) -> Result<TcpStream, OpenError> {
    if remaining_ms(deadline).is_none() {
        return Err(OpenError::Timeout);
    }
    let addrs: Vec<_> = authority
        .to_socket_addrs()
        .map_err(|_| OpenError::Connection)?
        .collect();
    if addrs.is_empty() {
        return Err(OpenError::Connection);
    }
    let mut last = OpenError::Connection;
    for addr in addrs {
        if stop_requested() {
            return Err(OpenError::Stopped);
        }
        let ms = remaining_ms(deadline).ok_or(OpenError::Timeout)?;
        match TcpStream::connect_timeout(&addr, Duration::from_millis(ms)) {
            Ok(s) => {
                let _ = s.set_read_timeout(Some(Duration::from_millis(50)));
                let _ = s.set_write_timeout(Some(Duration::from_millis(ms)));
                return Ok(s);
            }
            Err(e) => {
                last = if e.kind() == std::io::ErrorKind::TimedOut {
                    OpenError::Timeout
                } else {
                    OpenError::Connection
                };
            }
        }
    }
    Err(last)
}

pub(crate) fn open_http(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: Option<&[u8]>,
    deadline: i128,
) -> Result<RawResponse, OpenError> {
    let Some(u) = split_url(url) else {
        return Err(OpenError::Connection);
    };
    if !u.scheme.eq_ignore_ascii_case("http") {
        // HTTPS needs a TLS client; the port's server crate has none (documented gap).
        return Err(OpenError::Connection);
    }
    let authority = if !u.authority.starts_with('[') && !u.authority.contains(':') {
        format!("{}:80", u.authority)
    } else {
        u.authority.clone()
    };
    let mut stream = connect_stream(&authority, deadline)?;
    let mut req = Vec::new();
    let path = if u.path.is_empty() { "/" } else { &u.path };
    req.extend_from_slice(format!("{method} {path} HTTP/1.1\r\n").as_bytes());
    req.extend_from_slice(format!("Host: {}\r\n", u.authority).as_bytes());
    req.extend_from_slice(b"Connection: close\r\n");
    for (k, v) in headers {
        req.extend_from_slice(k.as_bytes());
        req.extend_from_slice(b": ");
        req.extend_from_slice(&header_wire_bytes(v));
        req.extend_from_slice(b"\r\n");
    }
    if let Some(b) = body {
        req.extend_from_slice(format!("Content-Length: {}\r\n", b.len()).as_bytes());
    }
    req.extend_from_slice(b"\r\n");
    if let Some(b) = body {
        req.extend_from_slice(b);
    }
    let mut sent = 0usize;
    while sent < req.len() {
        if stop_requested() {
            return Err(OpenError::Stopped);
        }
        let ms = remaining_ms(deadline).ok_or(OpenError::Timeout)?;
        let _ = stream.set_write_timeout(Some(Duration::from_millis(ms)));
        match stream.write(&req[sent..]) {
            Ok(0) => return Err(OpenError::Connection),
            Ok(n) => sent += n,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                if remaining_ms(deadline).is_none() {
                    return Err(OpenError::Timeout);
                }
            }
            Err(_) => return Err(OpenError::Connection),
        }
    }
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 16 << 10];
    let head_end = loop {
        if let Some(pos) = find_bytes(&buf, b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 64 << 10 {
            return Err(OpenError::Connection);
        }
        if stop_requested() {
            return Err(OpenError::Stopped);
        }
        if remaining_ms(deadline).is_none() {
            return Err(OpenError::Timeout);
        }
        match stream.read(&mut tmp) {
            Ok(0) => return Err(OpenError::Connection),
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
            Err(_) => return Err(OpenError::Connection),
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let leftover = buf[head_end + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split(' ')
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or(OpenError::Connection)?;
    let mut content_type = None;
    let mut content_length = None;
    let mut transfer_chunked = false;
    for line in lines {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let value = v.trim();
        if key.eq_ignore_ascii_case("content-type") {
            content_type = Some(value.to_string());
        }
        if key.eq_ignore_ascii_case("content-length") {
            content_length = value.parse().ok();
        }
        if key.eq_ignore_ascii_case("transfer-encoding") && !value.eq_ignore_ascii_case("identity") {
            transfer_chunked = true;
        }
    }
    Ok(RawResponse {
        status,
        content_type,
        content_length,
        transfer_chunked,
        stream,
        leftover,
    })
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkState {
    Size,
    Data(usize),
    DataCrlf,
    Done,
}

pub(crate) struct ResponseReader {
    stream: TcpStream,
    raw: Vec<u8>,
    pos: usize,
    decoded: Vec<u8>,
    eof: bool,
    chunked: bool,
    chunk_state: ChunkState,
    stamp: i128,
    deadline: i128,
    check_stop: bool,
    pub(crate) truncated: bool,
}

impl ResponseReader {
    pub(crate) fn new(resp: RawResponse, deadline: i128, check_stop: bool) -> ResponseReader {
        let chunked = resp.transfer_chunked;
        let mut r = ResponseReader {
            stream: resp.stream,
            raw: Vec::new(),
            pos: 0,
            decoded: Vec::new(),
            eof: false,
            chunked,
            chunk_state: if chunked { ChunkState::Size } else { ChunkState::Done },
            stamp: now(),
            deadline,
            check_stop,
            truncated: false,
        };
        if chunked {
            r.raw = resp.leftover;
            r.decode_chunks();
        } else {
            r.decoded = resp.leftover;
            r.chunk_state = ChunkState::Done;
        }
        r
    }

    fn decode_chunks(&mut self) {
        loop {
            match self.chunk_state {
                ChunkState::Done => return,
                ChunkState::Size => {
                    let Some(rel) = find_bytes(&self.raw[self.pos..], b"\r\n") else {
                        return;
                    };
                    let line_start = self.pos;
                    let line_end = self.pos + rel;
                    let line = &self.raw[line_start..line_end];
                    let size_text = line.split(|b| *b == b';').next().unwrap_or(line);
                    let text = String::from_utf8_lossy(size_text);
                    let size = usize::from_str_radix(text.trim(), 16).ok();
                    self.pos = line_end + 2;
                    match size {
                        Some(0) => {
                            self.chunk_state = ChunkState::Done;
                            self.eof = true;
                            return;
                        }
                        Some(n) => self.chunk_state = ChunkState::Data(n),
                        None => {
                            self.truncated = true;
                            self.eof = true;
                            return;
                        }
                    }
                }
                ChunkState::Data(n) => {
                    let avail = self.raw.len().saturating_sub(self.pos);
                    this_take_decoded(self, n.min(avail));
                    if n == 0 {
                        self.chunk_state = ChunkState::DataCrlf;
                    } else if avail == 0 {
                        return;
                    }
                }
                ChunkState::DataCrlf => {
                    if self.raw.len().saturating_sub(self.pos) < 2 {
                        return;
                    }
                    if &self.raw[self.pos..self.pos + 2] == b"\r\n" {
                        self.pos += 2;
                        self.chunk_state = ChunkState::Size;
                    } else {
                        self.truncated = true;
                        self.eof = true;
                        return;
                    }
                }
            }
        }
    }

    fn fill(&mut self) -> Result<(), ReadError> {
        if self.check_stop && stop_requested() {
            return Err(ReadError::Stopped);
        }
        if remaining_ms(self.deadline).is_none() {
            return Err(ReadError::Timeout);
        }
        let mut tmp = [0u8; 64 << 10];
        match self.stream.read(&mut tmp) {
            Ok(0) => {
                if self.chunked && self.chunk_state != ChunkState::Done {
                    self.truncated = true;
                    return Err(ReadError::Truncated);
                }
                self.eof = true;
                Ok(())
            }
            Ok(n) => {
                self.stamp = now();
                if self.chunked {
                    self.raw.extend_from_slice(&tmp[..n]);
                    self.decode_chunks();
                } else {
                    self.decoded.extend_from_slice(&tmp[..n]);
                }
                Ok(())
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                if self.check_stop && stop_requested() {
                    Err(ReadError::Stopped)
                } else if remaining_ms(self.deadline).is_none() {
                    Err(ReadError::Timeout)
                } else {
                    Ok(())
                }
            }
            Err(_) => Err(ReadError::Connection),
        }
    }

    pub(crate) fn next_line(&mut self) -> Result<Option<(Vec<u8>, i128)>, ReadError> {
        loop {
            if let Some(pos) = self.decoded.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = self.decoded.drain(..=pos).collect();
                return Ok(Some((line, self.stamp)));
            }
            if self.eof || self.truncated {
                return Ok(None);
            }
            self.fill()?;
        }
    }

    pub(crate) fn read_chunk(&mut self) -> Result<Option<Vec<u8>>, ReadError> {
        loop {
            if !self.decoded.is_empty() {
                return Ok(Some(std::mem::take(&mut self.decoded)));
            }
            if self.eof || self.truncated {
                if self.truncated {
                    return Err(ReadError::Truncated);
                }
                return Ok(None);
            }
            self.fill()?;
        }
    }

    pub(crate) fn read_all(&mut self, limit: usize) -> Result<Vec<u8>, ReadError> {
        loop {
            if self.decoded.len() > limit {
                return Err(ReadError::TooLarge);
            }
            if self.eof || self.truncated {
                if self.truncated {
                    return Err(ReadError::Truncated);
                }
                return Ok(std::mem::take(&mut self.decoded));
            }
            self.fill()?;
        }
    }
}

fn this_take_decoded(r: &mut ResponseReader, n: usize) {
    if n == 0 {
        return;
    }
    let end = r.pos + n;
    let slice = r.raw[r.pos..end].to_vec();
    r.decoded.extend_from_slice(&slice);
    r.pos = end;
    if let ChunkState::Data(rem) = r.chunk_state {
        let left = rem.saturating_sub(n);
        r.chunk_state = if left == 0 {
            ChunkState::DataCrlf
        } else {
            ChunkState::Data(left)
        };
    }
    if r.pos == r.raw.len() {
        r.raw.clear();
        r.pos = 0;
    } else if r.pos > 64 << 10 {
        r.raw.drain(..r.pos);
        r.pos = 0;
    }
}

pub(crate) struct RefusalBody {
    pub(crate) bytes: Vec<u8>,
    pub(crate) complete: bool,
    pub(crate) timeout: bool,
}

/// Read a refusal body up to 16 KiB, waiting until `deadline`; exact bodies must arrive complete.
pub(crate) fn read_refusal_body(resp: &mut RawResponse, deadline: i128, _complete_required: bool) -> RefusalBody {
    if resp.transfer_chunked {
        return RefusalBody {
            bytes: Vec::new(),
            complete: true,
            timeout: false,
        };
    }
    let declared = resp.content_length;
    if let Some(n) = declared {
        if n > 16 << 10 {
            return RefusalBody {
                bytes: Vec::new(),
                complete: true,
                timeout: false,
            };
        }
    }
    let want = declared.unwrap_or(16 << 10).min(16 << 10);
    let exact = declared.is_some();
    let mut bytes = std::mem::take(&mut resp.leftover);
    if bytes.len() > want {
        bytes.truncate(want);
    }
    let mut complete = if exact {
        bytes.len() >= want
    } else {
        false
    };
    let mut timeout = false;
    if !complete {
        let mut tmp = [0u8; 16 << 10];
        loop {
            if stop_requested() {
                return RefusalBody {
                    bytes: Vec::new(),
                    complete: false,
                    timeout: false,
                };
            }
            if remaining_ms(deadline).is_none() {
                timeout = true;
                break;
            }
            let _ = resp.stream.set_read_timeout(Some(Duration::from_millis(50)));
            match resp.stream.read(&mut tmp) {
                Ok(0) => {
                    complete = !exact;
                    break;
                }
                Ok(n) => {
                    let room = want.saturating_sub(bytes.len());
                    let take = room.min(n);
                    bytes.extend_from_slice(&tmp[..take]);
                    if exact && bytes.len() >= want {
                        complete = true;
                        break;
                    }
                    if bytes.len() >= want && !exact {
                        // Read to EOF for the unbounded body; keep scanning without storing.
                    }
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) => {}
                Err(_) => {
                    complete = !exact;
                    break;
                }
            }
        }
    }
    RefusalBody {
        bytes,
        complete,
        timeout,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOLDEN_CHAT: &str = "{\"model\": \".tensorfold-benchmark\", \"max_tokens\": 256, \"temperature\": 1.0, \"seed\": 1234, \"stream\": true, \"stream_options\": {\"include_usage\": true}, \"presence_penalty\": 0.0, \"frequency_penalty\": 0.0, \"top_k\": 20, \"top_p\": 0.95, \"draft\": false, \"messages\": [{\"role\": \"user\", \"content\": \"Explain how matrix multiplication uses a GPU in plain English, then give a small numerical example.\"}], \"chat_template_kwargs\": {\"enable_thinking\": false}}";
    const GOLDEN_CODE: &str = "{\"model\": \".tensorfold-benchmark\", \"max_tokens\": 256, \"temperature\": 0.0, \"seed\": 1238, \"stream\": true, \"stream_options\": {\"include_usage\": true}, \"presence_penalty\": 0.0, \"frequency_penalty\": 0.0, \"prompt\": \"Write a short Python function that computes the Fibonacci sequence and explain it.\"}";

    fn sha_hex(bytes: &[u8]) -> String {
        use sha2::{Digest as _, Sha256};
        crate::benchmark_receipt::hex(&Sha256::digest(bytes))
    }

    /// Upstream: `benchmark_stream_test.zig:37  test "request bodies equal
    /// the golden bytes, routes and headers, and a chat reply is measured"`
    /// — the pure golden body half (the live fake server's measurement walk
    /// is skipped: the port speaks HTTP without TLS and the walk lives in
    /// the upstream network suite).
    #[test]
    fn request_bodies_equal_the_golden_bytes() {
        assert_eq!(
            sha_hex(GOLDEN_CHAT.as_bytes()),
            "1f13ffe30999c85cb4ecc0bfc89ec9f262ebb2cc262935d1c1200d259bc7d74a"
        );
        assert_eq!(
            sha_hex(GOLDEN_CODE.as_bytes()),
            "a7528481b784a481f7a6c8365b87becec36c73294f4a02ef95bc1c5f591c75a6"
        );
        let chat = body(
            ".tensorfold-benchmark",
            FIXTURES[1],
            256,
            1.0,
            1234,
            true,
        );
        assert_eq!(String::from_utf8(chat).unwrap(), GOLDEN_CHAT);
        let code = body(
            ".tensorfold-benchmark",
            FIXTURES[0],
            256,
            0.0,
            1238,
            false,
        );
        assert_eq!(String::from_utf8(code).unwrap(), GOLDEN_CODE);
    }

    /// Upstream: `benchmark_stream_test.zig:337  test "the endpoint keeps a
    /// prefix, adds /v1 once and refuses other schemes, credentials and queries"`.
    #[test]
    fn the_endpoint_keeps_a_prefix_adds_v1_once_and_refuses_other_schemes_credentials_and_queries() {
        let mut problem = String::new();
        for (base, chat, want) in [
            ("http://127.0.0.1:8080", true, "http://127.0.0.1:8080/v1/chat/completions"),
            ("http://127.0.0.1:8080/v1/", false, "http://127.0.0.1:8080/v1/completions"),
            ("HTTPS://example.test/proxy/", false, "https://example.test/proxy/v1/completions"),
        ] {
            assert_eq!(endpoint(base, chat, &mut problem).as_deref(), Some(want));
        }
        for bad in [
            "file:///tmp/model",
            "http://test:password@example.test",
            "https://example.test?key=x",
            "https://example.test#frag",
            "ftp://example.test",
        ] {
            assert!(endpoint(bad, false, &mut problem).is_none(), "{bad}");
        }
    }

    /// Upstream: `benchmark_stream_test.zig:375  test "chat CLI: managed
    /// validation rejects C1 while legacy raw headers retain main's bytes"`.
    #[test]
    fn chat_cli_managed_validation_rejects_c1_while_legacy_raw_headers_retain_mains_bytes() {
        assert!(raw_header("\u{7f}").is_none());
        for cp in 0x80u32..0xa0 {
            let token = format!("fixture-{}", char::from_u32(cp).unwrap());
            let raw = raw_header(&token).unwrap();
            assert!(raw.starts_with(b"Bearer "));
            assert_eq!(&raw[7..], token.as_bytes());
        }
        let latin1 = "fixture-caf\u{e9}";
        assert_eq!(raw_header(latin1).unwrap(), b"Bearer fixture-caf\xe9");
    }

    /// Upstream: `benchmark_stream_test.zig:515  test "thinking benchmark:
    /// discovery reads only the selected model once"` — the pure
    /// `thinkingSwitch` checks (the one-request discovery walk is skipped
    /// with the live-server network walks).
    #[test]
    fn thinking_benchmark_thinking_switch_reads_only_the_selected_model() {
        for raw in [
            "{}",
            "{\"data\":[{\"id\":\"m\"}]}",
            "{\"data\":[{\"id\":\"m\",\"capabilities\":{\"thinking_switch\":1}}]}",
            "{\"data\":[{\"id\":\"m\",\"capabilities\":{\"thinking_switch\":true}},{\"id\":\"m\",\"capabilities\":{\"thinking_switch\":false}}]}",
        ] {
            let v = json_parse::parse(raw.as_bytes()).unwrap();
            assert_eq!(thinking_switch(&v, "m"), None, "{raw}");
        }
        let v = json_parse::parse(b"{\"data\":[{\"id\":\"other\",\"capabilities\":{\"thinking_switch\":true}},{\"id\":\"m\",\"capabilities\":{\"thinking_switch\":false}}]}").unwrap();
        assert_eq!(thinking_switch(&v, "m"), Some(false));
    }

    /// Upstream's `thinking benchmark` default-mode body rule: unsupported
    /// and inapplicable thinking omit the off field. Port-added pure check.
    #[test]
    fn thinking_benchmark_unsupported_and_inapplicable_thinking_omit_the_off_field() {
        for (sw, app) in [(Some(false), Some(true)), (Some(true), Some(false)), (None, Some(false))] {
            let out = body_mode("m", FIXTURES[1], 4, 0.0, 1234, false, sw, app);
            let text = String::from_utf8(out).unwrap();
            assert!(!text.contains("chat_template_kwargs"), "{sw:?} {app:?}");
        }
    }
    fn opts(tokens: u32, serial: bool, timeout_s: f64) -> Opts {
        Opts {
            tokens,
            reps: 1,
            temperatures: vec![1.0, 0.0],
            serial,
            timeout_s,
            chat_only: false,
        }
    }

    fn one(
        f: &crate::benchmark_fake::Fake,
        fixture: Fixture,
        o: &Opts,
        t: f64,
        seed: u32,
    ) -> Sample {
        attempt(
            &Target {
                base: f.url(""),
                served: ".tensorfold-benchmark".into(),
                ..Target::default()
            },
            o,
            fixture,
            t,
            seed,
            0,
            None,
        )
    }

    /// Upstream: `benchmark_stream_test.zig:37  test "request bodies equal
    /// the golden bytes, routes and headers, and a chat reply is measured"`.
    #[test]
    fn request_bodies_equal_the_golden_bytes_routes_and_headers_and_a_chat_reply_is_measured() {
        use crate::benchmark_fake::{reply, Fake, Route};
        let f = Fake::start(vec![
            Route::new("POST", "/v1/chat/completions", vec![reply(true, 256, 12)]),
            Route::new("POST", "/v1/completions", vec![reply(false, 256, 12)]),
        ]);
        let s = one(&f, FIXTURES[1], &opts(256, true, 5.0), 1.0, 1234);
        assert_eq!(s.status, Status::Ok);
        assert_eq!(
            String::from_utf8(f.request(0).body.clone()).unwrap(),
            GOLDEN_CHAT
        );
        assert_eq!(
            f.header(0, "accept").as_deref(),
            Some(b"text/event-stream".as_slice())
        );
        assert_eq!(
            (s.prompt_tokens, s.completion_tokens, s.cached_tokens),
            (Some(24), Some(256), Some(0))
        );
        assert_eq!(
            s.delivery_tps,
            Some(255.0 / s.delivery_seconds.unwrap())
        );
        assert!(s.ttft_seconds.unwrap() < s.end_to_end_seconds.unwrap());
        assert_eq!(
            (s.server_decode_tps, s.server_decode_seconds, s.prefill_seconds),
            (Some(42.0), None, Some(0.03))
        );
        assert_eq!(s.token_sha.as_deref(), Some("0123456789ab"));
        let _ = one(&f, FIXTURES[0], &opts(256, false, 5.0), 0.0, 1238);
        assert_eq!(f.request(1).path, "/v1/completions");
        assert_eq!(
            String::from_utf8(f.request(1).body.clone()).unwrap(),
            GOLDEN_CODE
        );
        f.stop();
    }

    /// Upstream: `benchmark_stream_test.zig:88  test "writes apart are
    /// measured, one write is unmeasured, and the head's bytes take its time"`.
    #[test]
    fn writes_apart_are_measured_one_write_is_unmeasured_and_the_heads_bytes_take_its_time() {
        use crate::benchmark_fake::{reply, Fake, Route, Write};
        let replies = reply(false, 4, 100);
        let mut all = Vec::new();
        for w in &replies {
            all.extend_from_slice(&w.bytes);
        }
        let f = Fake::start(vec![Route::new(
            "POST",
            "/v1/completions",
            vec![replies, vec![Write::new(all)]],
        )]);
        let apart = one(&f, FIXTURES[0], &opts(4, false, 5.0), 1.0, 1234);
        assert!(apart.status == Status::Ok && apart.delivery_seconds.unwrap() >= 0.050);
        assert!(apart.ttft_seconds.unwrap() < 0.5 && apart.delivery_seconds.unwrap() < 0.5);
        let together = one(&f, FIXTURES[0], &opts(4, false, 5.0), 1.0, 1234);
        assert!(together.status == Status::Unmeasured && together.delivery_seconds.is_none());
        f.stop();
    }

    /// Upstream: `benchmark_stream_test.zig:141  test "status, media type
    /// and redirects decide before any line is read"`.
    #[test]
    fn status_media_type_and_redirects_decide_before_any_line_is_read() {
        use crate::benchmark_fake::{head_of, json_reply, reply, Fake, Route, Write};
        let charset = reply(false, 4, 0);
        let mut bytes = charset[0].bytes.clone();
        for w in &charset[1..] {
            bytes.extend_from_slice(&w.bytes);
        }
        let text = String::from_utf8(bytes).unwrap();
        let with_charset = text.replace("text/event-stream", "text/event-stream; charset=utf-8");
        let f = Fake::start(vec![Route::new(
            "POST",
            "/v1/completions",
            vec![
                json_reply("503 Service Unavailable", "not public"),
                json_reply("200 OK", "{}"),
                vec![Write::new(
                    "HTTP/1.1 307 Temporary Redirect\r\nLocation: /elsewhere\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )],
                vec![Write::new(with_charset.into_bytes())],
            ],
        )]);
        for want in [
            ErrorCode::HttpError,
            ErrorCode::InvalidStream,
            ErrorCode::HttpError,
        ] {
            assert_eq!(
                one(&f, FIXTURES[0], &opts(4, false, 5.0), 0.0, 1234).error_code,
                Some(want)
            );
        }
        assert_eq!(f.count(), 3);
        let s = one(&f, FIXTURES[0], &opts(4, false, 5.0), 0.0, 1234);
        assert_eq!(s.error_code, Some(ErrorCode::UnmeasuredDelivery));
        assert_eq!(s.status, Status::Unmeasured);
        let _ = head_of;
        f.stop();
    }

    /// Upstream: `benchmark_stream_test.zig:228  test "a closed port is a
    /// connection error, chunked SSE is read, and a cut chunk is truncated"`.
    #[test]
    fn a_closed_port_is_a_connection_error_chunked_sse_is_read_and_a_cut_chunk_is_truncated() {
        use crate::benchmark_fake::{reply, Fake, Route, Write};
        let closed = Fake::start(vec![]);
        let dead = closed.url("");
        closed.stop();
        let t = Target {
            base: dead,
            served: "m".into(),
            ..Target::default()
        };
        let s = attempt(
            &t,
            &opts(4, false, 5.0),
            FIXTURES[0],
            0.0,
            1234,
            0,
            None,
        );
        assert_eq!(s.error_code, Some(ErrorCode::ConnectionError));

        let whole = {
            let r = reply(false, 4, 0);
            let mut all = Vec::new();
            for w in r {
                all.extend_from_slice(&w.bytes);
            }
            all
        };
        let at = std::str::from_utf8(&whole)
            .unwrap()
            .find("\r\n\r\n")
            .unwrap()
            + 4;
        let body = &whole[at..];
        let half = std::str::from_utf8(body)
            .unwrap()
            .find("data: {\"choices\": [{\"index\": 0, \"text\": \" output")
            .unwrap();
        let chunked_head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        let ok = vec![
            Write::paused(
                format!(
                    "{chunked_head}{:x}\r\n{}\r\n",
                    half,
                    std::str::from_utf8(&body[..half]).unwrap()
                ),
                15,
            ),
            Write::new(format!(
                "{:x}\r\n{}\r\n0\r\n\r\n",
                body.len() - half,
                std::str::from_utf8(&body[half..]).unwrap()
            )),
        ];
        let cut = vec![Write::new(format!(
            "{chunked_head}{:x}\r\n{}",
            body.len(),
            std::str::from_utf8(&body[..half]).unwrap()
        ))];
        let f = Fake::start(vec![Route::new(
            "POST",
            "/v1/completions",
            vec![ok, cut],
        )]);
        assert_eq!(
            one(&f, FIXTURES[0], &opts(4, false, 5.0), 0.0, 1234).status,
            Status::Ok
        );
        assert_eq!(
            one(&f, FIXTURES[0], &opts(4, false, 5.0), 0.0, 1234).error_code,
            Some(ErrorCode::TruncatedStream)
        );
        f.stop();
    }

    /// Upstream: `benchmark_stream_test.zig:273  test "the run sends a
    /// warm-up and the repeats per cell, keeping only a failed warm-up"`.
    #[test]
    fn the_run_sends_a_warm_up_and_the_repeats_per_cell_keeping_only_a_failed_warm_up() {
        use crate::benchmark_fake::{event, head_of, reply, Fake, Route, Write};
        let f = Fake::start(vec![
            Route::new("POST", "/v1/completions", vec![reply(false, 4, 2)]),
            Route::new("POST", "/v1/chat/completions", vec![reply(true, 4, 2)]),
        ]);
        let mut calls = 0usize;
        {
            let mut call = |_: &Sample| calls += 1;
            let mut progress = Progress {
                call: &mut call,
                said: None,
            };
            let o = Opts {
                tokens: 4,
                reps: 2,
                temperatures: vec![1.0, 0.0],
                serial: false,
                timeout_s: 5.0,
                chat_only: false,
            };
            let samples = run(
                &Target {
                    base: f.url("/v1"),
                    served: "example/model".into(),
                    ..Target::default()
                },
                &o,
                Some(&mut progress),
            );
            assert!(samples.len() == 8 && f.count() == 12 && calls == 12);
            for cell in 0..4usize {
                for (k, seed) in [1234u32, 1234, 1235].into_iter().enumerate() {
                    let b = &f.request(cell * 3 + k).body;
                    let text = String::from_utf8_lossy(b);
                    assert!(text.contains(&format!("\"seed\": {seed},")), "{text}");
                    assert_eq!(cell < 2, text.contains("\"top_k\": 20"));
                }
            }
            for (i, s) in samples.iter().enumerate() {
                assert_eq!(s.temperature, if i < 4 { 1.0 } else { 0.0 });
                assert!(s.repeat >= 0);
            }
        }
        drop(f);
        let mut err_head = head_of("200 OK", "text/event-stream");
        err_head.extend_from_slice(
            event("{\"error\": {\"message\": \"warm-up failed\"}}").as_bytes(),
        );
        let g = Fake::start(vec![
            Route::new(
                "POST",
                "/v1/completions",
                vec![vec![Write::new(err_head)], reply(false, 4, 2)],
            ),
            Route::new("POST", "/v1/chat/completions", vec![reply(true, 4, 2)]),
        ]);
        let o = Opts {
            tokens: 4,
            reps: 5,
            temperatures: vec![0.0],
            serial: false,
            timeout_s: 5.0,
            chat_only: false,
        };
        let kept = run(
            &Target {
                base: g.url(""),
                served: "example/model".into(),
                ..Target::default()
            },
            &o,
            None,
        );
        let code_rows = kept.iter().filter(|s| s.fixture_id == "code").count();
        assert_eq!(code_rows, 6);
        assert_eq!(kept[0].repeat, -1);
        assert_eq!(kept[0].error_code, Some(ErrorCode::ServerError));
        g.stop();
    }

    /// Upstream: `benchmark_stream_test.zig:389  test "a refused attempt
    /// keeps its fixed sample and code and hands back the server's reason,
    /// cleaned, waiting 100 ms at most"` — the healed lines.
    #[test]
    fn a_refused_attempt_keeps_its_fixed_sample_and_code_and_hands_back_the_servers_reason() {
        use crate::benchmark_fake::{json_reply, Fake, Route, Write};
        let greedy = "{\"error\": {\"message\": \"this engine decodes greedily only: send temperature 0 or leave it out\", \"type\": \"invalid_request_error\"}}";
        let long = "y".repeat(400);
        let f = Fake::start(vec![Route::new(
            "POST",
            "/v1/completions",
            vec![
                json_reply("400 Bad Request", greedy),
                json_reply("503 Service Unavailable", "not public\nsecond line"),
                vec![Write::new(
                    "HTTP/1.1 404 Not Found\r\nContent-Type: text/html\r\nContent-Length: 15\r\nConnection: close\r\n\r\n<html>x</html>\n",
                )],
                json_reply(
                    "400 Bad Request",
                    "{\"error\": \"bad\\u001b[31m red\\u0007\\nline\"}",
                ),
                json_reply("400 Bad Request", &format!("{{\"detail\": \"{long}\"}}")),
            ],
        )]);
        let t = Target {
            base: f.url(""),
            served: "m".into(),
            ..Target::default()
        };
        let mut said = String::from("stale");
        let heard = attempt(
            &t,
            &opts(4, false, 5.0),
            FIXTURES[0],
            1.0,
            1234,
            0,
            Some(&mut said),
        );
        assert_eq!(
            said,
            "HTTP 400: this engine decodes greedily only: send temperature 0 or leave it out"
        );
        assert_eq!(heard.error_code, Some(ErrorCode::HttpError));
        assert_eq!(heard.status, Status::Error);
        assert!(heard.end_to_end_seconds.is_some());
        for want in ["HTTP 503: not public", "HTTP 404", "HTTP 400: bad red line"] {
            attempt(
                &t,
                &opts(4, false, 5.0),
                FIXTURES[0],
                0.0,
                1234,
                0,
                Some(&mut said),
            );
            assert_eq!(said, want);
        }
        attempt(
            &t,
            &opts(4, false, 5.0),
            FIXTURES[0],
            0.0,
            1234,
            0,
            Some(&mut said),
        );
        assert_eq!(said.len(), "HTTP 400: ".len() + 303);
        assert!(said.ends_with("y..."));
        f.stop();
    }

    /// Upstream: `benchmark_stream_test.zig:515  test "thinking benchmark:
    /// discovery reads only the selected model once"`.
    #[test]
    fn thinking_benchmark_discovery_reads_only_the_selected_model_once() {
        use crate::benchmark_fake::{json_reply, Fake, Route};
        let f = Fake::start(vec![Route::new(
            "GET",
            "/v1/models",
            vec![json_reply(
                "200 OK",
                "{\"data\":[{\"id\":\"other\",\"capabilities\":{\"thinking_switch\":true}},{\"id\":\"m\",\"capabilities\":{\"thinking_switch\":false}}]}",
            )],
        )]);
        let found = discover_thinking(&Target {
            base: f.url("/v1"),
            served: "m".into(),
            ..Target::default()
        });
        assert_eq!(found.switchable, Some(false));
        assert_eq!(f.count(), 1);
        f.stop();
    }

    /// Upstream: `benchmark_stream_test.zig:508  test "a reply of exactly
    /// the limit is read, and one byte more is too large"`.
    #[test]
    fn a_reply_of_exactly_the_limit_is_read_and_one_byte_more_is_too_large() {
        use crate::benchmark_fake::{json_reply, Fake, Route};
        let f = Fake::start(vec![Route::new(
            "GET",
            "/x",
            vec![
                json_reply("200 OK", "[1234]"),
                json_reply("200 OK", "[12345]"),
            ],
        )]);
        let url = f.url("/x");
        let at = fetch(&Fetch::get(&url, 6, 5.0));
        assert!(at.failed == FetchFailed::None && at.body == b"[1234]");
        let over = fetch(&Fetch::get(&url, 6, 5.0));
        assert_eq!(over.failed, FetchFailed::TooLarge);
        f.stop();
    }

}
