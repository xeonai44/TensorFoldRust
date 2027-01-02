//! One request's journal records and reply capture: its start before any
//! work, its resolved settings, then its reply in one finish.
//!
//! Port of `zig/src/server/request_trace.zig` (324 lines): the reply-log
//! wrapper (upstream `request_log_replies_test.zig`'s trace walks) and the
//! request-journal half (`begin`/`prepared`/`finish`/`refuse`, base64 replay
//! bytes, crash quarantine) over `request_journal.rs`.

use crate::request_log::{self, Reply};
use serde_json::{json, Map, Value};
use sha2::{Digest as _, Sha256};
use std::path::PathBuf;
#[cfg(unix)]
use std::sync::{Arc, Mutex};

/// The request journal a trace writes to; a shared handle to the one journal
/// `serve` opened. `None` keeps every request working as without one.
///
/// Upstream: `journal: ?*Journal` in `request_trace.zig:22  Trace`.
#[cfg(unix)]
pub type SharedJournal = Arc<Mutex<crate::request_journal::Journal>>;

/// The reply bytes a finish keeps for replay; a longer reply keeps its size,
/// SHA-256 and token hash.
///
/// Upstream: `request_trace.zig:15  pub const reply_limit`.
pub const REPLY_LIMIT: usize = 4 << 20;
/// The reply text and reasoning one reply record keeps together; a longer
/// reply is recorded truncated.
///
/// Upstream: `request_trace.zig:17  pub const text_limit`.
pub const TEXT_LIMIT: usize = 256 << 10;
/// Upstream: `request_trace.zig:18  pub const quarantine_message`.
pub const QUARANTINE_MESSAGE: &str =
    "this request was in flight when the server crashed and is quarantined; its operator can clear it";

/// The finish's measures: several generations sum their counts and keep the
/// last one's timings.
///
/// Upstream: `Trace.Timing`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub queue_ms: f64,
    pub ttft_ms: Option<f64>,
    pub decode_tps: f64,
    pub prompt: usize,
    pub cached: usize,
    pub completion: usize,
}

/// A generation's measures, as the done log line reports them.
///
/// Upstream: `Trace.timed`'s `r` argument.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timed {
    pub queued_s: f64,
    pub ttft_s: Option<f64>,
    pub decode_tps: f64,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
}

/// A reply trace: reply-log capture and the reply record's write.
///
/// Upstream: `request_trace.zig:21  pub const Trace`.
#[derive(Clone, Debug)]
pub struct Trace {
    /// The request journal, when `TENSORFOLD_REQUEST_JOURNAL` is on.
    ///
    /// Upstream: `request_trace.zig:22  journal: ?*Journal`.
    #[cfg(unix)]
    pub journal: Option<SharedJournal>,
    pub id: String,
    pub status: u16,
    pub stream: bool,
    pub done: bool,
    pub failed: bool,
    /// Whether [`Trace::begin`] ran (the journal saw the start).
    ///
    /// Upstream: `started: bool`.
    pub started: bool,
    /// Whether this request's fingerprint is quarantined after crashes.
    ///
    /// Upstream: `quarantined: bool`.
    pub quarantined: bool,
    pub whole: bool,
    pub size: usize,
    pub sha: Sha256,
    pub kept: Vec<u8>,
    pub token_sha256: Option<String>,
    pub timing: Option<Timing>,
    /// TENSORFOLD_REQUEST_LOG_REPLIES: where the one reply record is appended.
    pub reply_log: Option<PathBuf>,
    pub text: Vec<u8>,
    pub reasoning: Vec<u8>,
    pub have_reasoning: bool,
    pub finish_reason: Option<String>,
    pub cut: bool,
    pub error_message: Option<String>,
    pub prompt_tokens: Option<i64>,
    pub cached_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
}


/// Builds a request's trace (reply log and journal), writes its typed request
/// line when `request_log_replies` is on, and starts the journal record.
/// Returns the trace and whether the request was quarantined.
///
/// Upstream: `openai.zig:211-216` (`runNamed`'s Trace and `begin`).
#[must_use]
pub fn begin_request(
    config: &crate::Config,
    id: &str,
    body: &Value,
    chat: bool,
    key: &str,
) -> (Trace, bool) {
    let reply_log = if config.request_log_replies {
        config.request_log.clone()
    } else {
        None
    };
    #[cfg(unix)]
    let mut trace = Trace::with_journal(id, reply_log, config.journal.clone());
    #[cfg(not(unix))]
    let mut trace = Trace::new(id, reply_log);
    let quarantined = trace.begin(body, chat, key);
    if config.request_log_replies {
        if let Some(path) = &config.request_log {
            request_log::append_request(path, Some(id), body, request_log::FILE_LIMIT);
        }
    }
    (trace, quarantined)
}

impl Trace {
    /// A trace for `id`, writing its reply record to `reply_log` when on.
    #[must_use]
    pub fn new(id: &str, reply_log: Option<PathBuf>) -> Trace {
        Trace {
            #[cfg(unix)]
            journal: None,
            id: id.to_string(),
            status: 0,
            stream: false,
            done: false,
            failed: false,
            started: false,
            quarantined: false,
            whole: true,
            size: 0,
            sha: Sha256::new(),
            kept: Vec::new(),
            token_sha256: None,
            timing: None,
            reply_log,
            text: Vec::new(),
            reasoning: Vec::new(),
            have_reasoning: false,
            finish_reason: None,
            cut: false,
            error_message: None,
            prompt_tokens: None,
            cached_tokens: None,
            completion_tokens: None,
        }
    }

    /// A trace with the request journal attached as well as the reply log.
    ///
    /// Upstream: `request_trace.zig:21`'s `Trace` initializer in `openai.runNamed`.
    #[cfg(unix)]
    #[must_use]
    pub fn with_journal(
        id: &str,
        reply_log: Option<PathBuf>,
        journal: Option<SharedJournal>,
    ) -> Trace {
        let mut t = Trace::new(id, reply_log);
        t.journal = journal;
        t
    }

    /// The journal is attached on this platform.
    #[cfg(unix)]
    #[must_use]
    pub fn has_journal(&self) -> bool {
        self.journal.is_some()
    }

    /// No journal off Unix.
    #[cfg(not(unix))]
    #[must_use]
    pub fn has_journal(&self) -> bool {
        false
    }

    /// A generation's measures, as the done log line reports them.
    ///
    /// Upstream: `request_trace.zig:43  pub fn timed`.
    pub fn timed(&mut self, r: Timed) {
        if !self.has_journal() && self.reply_log.is_none() {
            return;
        }
        let before = self.timing.unwrap_or_default();
        self.timing = Some(Timing {
            queue_ms: r.queued_s * 1000.0,
            ttft_ms: r.ttft_s.map(|s| s * 1000.0),
            decode_tps: r.decode_tps,
            prompt: before.prompt + r.prompt_tokens,
            cached: before.cached + r.cached_tokens,
            completion: before.completion + r.completion_tokens,
        });
    }

    /// Writes the start before any work; true when this key's same request is
    /// quarantined, which the caller refuses.
    ///
    /// Upstream: `request_trace.zig:57  pub fn begin`.
    pub fn begin(&mut self, body: &Value, chat: bool, key: &str) -> bool {
        #[cfg(unix)]
        {
            if self.journal.is_none() {
                return false;
            }
            let fp = crate::request_journal::fingerprint(key, chat, body);
            self.started = true;
            {
                let j = self.journal.as_ref().expect("checked").lock().unwrap();
                self.quarantined = j.quarantined(fp);
            }
            self.start(body, chat, &fp);
            self.quarantined
        }
        #[cfg(not(unix))]
        {
            let _ = (body, chat, key);
            false
        }
    }

    /// The start record: path, fingerprint, seed and the redacted body, or
    /// its size when too large for one record.
    ///
    /// Upstream: `request_trace.zig:65  fn start`.
    #[cfg(unix)]
    fn start(
        &self,
        body: &Value,
        chat: bool,
        fp: &crate::request_journal::Fingerprint,
    ) {
        let Some(journal) = &self.journal else {
            return;
        };
        let mut j = journal.lock().unwrap();
        let mut o = j.record("start", Some(&self.id));
        o.insert(
            "path".into(),
            json!(if chat {
                "/v1/chat/completions"
            } else {
                "/v1/completions"
            }),
        );
        o.insert("fingerprint".into(), json!(hex_text(fp)));
        o.insert(
            "seed".into(),
            body.get("seed").cloned().unwrap_or(Value::Null),
        );
        let redacted = request_log::redact(body);
        let counted = serde_json::to_string(&redacted)
            .map(|s| s.len())
            .unwrap_or(0);
        // a body too large for one record keeps its size; replay then needs --body
        if counted + 4096 <= crate::request_journal::RECORD_LIMIT {
            o.insert("body".into(), redacted);
        } else {
            o.insert("body_bytes".into(), json!(counted));
        }
        j.append(Value::Object(o));
    }

    /// The settings the server resolved before the engine saw the request;
    /// its seed is what a replay needs.
    ///
    /// Upstream: `request_trace.zig:83  pub fn prepared`.
    pub fn prepared(
        &mut self,
        request: &tensorfold_engine::Request<'_>,
        thinking: bool,
        effort: Option<&str>,
    ) {
        #[cfg(unix)]
        {
            let Some(journal) = &self.journal else {
                return;
            };
            let mut j = journal.lock().unwrap();
            let mut o = j.record("prepared", Some(&self.id));
            if let Some(s) = &request.sampling {
                o.insert("seed".into(), json!(s.seed));
                o.insert("temperature".into(), json!(s.temperature));
                o.insert("top_k".into(), json!(s.top_k));
                o.insert("top_p".into(), json!(s.top_p));
                o.insert("min_p".into(), json!(s.min_p));
            } else {
                o.insert("seed".into(), Value::Null);
            }
            o.insert("max_tokens".into(), json!(request.max_tokens));
            o.insert("drafts".into(), json!(request.drafts));
            o.insert("thinking".into(), json!(thinking));
            o.insert(
                "reasoning_effort".into(),
                effort.map_or(Value::Null, |s| json!(s)),
            );
            o.insert("prompt_tokens".into(), json!(request.prompt.len()));
            let sha = crate::tokens::token_sha256(request.prompt);
            o.insert(
                "prompt_sha256".into(),
                json!(std::str::from_utf8(&sha).unwrap_or_default()),
            );
            j.append(Value::Object(o));
        }
        #[cfg(not(unix))]
        {
            let _ = (request, thinking, effort);
        }
    }

    /// The stream opened with status 200.
    ///
    /// Upstream: `Trace.open`.
    pub fn open(&mut self) {
        self.stream = true;
        self.status = 200;
    }

    /// One streamed event; None closes the stream.
    ///
    /// Upstream: `Trace.event`.
    pub fn event(&mut self, payload: Option<&Value>) {
        if let Some(p) = payload {
            if p.get("error").is_some() {
                self.failed = true;
            }
            self.keep(b"data: ");
            if let Some(p) = payload {
                self.keep_json(p);
            }
            self.keep(b"\n\n");
            if let Some(p) = payload {
                self.capture(p, "delta");
            }
        } else {
            self.keep(b"data: [DONE]\n\n");
            self.done = true;
        }
    }

    /// Keepalive bytes sent while the stream is silent.
    ///
    /// Upstream: `Trace.keepalive` (request_trace.zig:318).
    pub fn keepalive(&mut self) {
        self.keep(b": keepalive\n\n");
    }

    /// One whole reply; a status of 400 and up records its fixed error text.
    ///
    /// Upstream: `Trace.reply`.
    pub fn reply(&mut self, status: u16, value: &Value) {
        self.status = status;
        if status >= 500 {
            self.failed = true;
        }
        self.keep_json(value);
        self.capture(value, "message");
        self.done = true;
    }

    /// The finish: status, outcome and the reply as the chat route produced
    /// it, written once the reply has gone; the reply record too when on.
    ///
    /// Upstream: `request_trace.zig:96  pub fn finish`.
    pub fn finish(&mut self) {
        #[cfg(unix)]
        if let Some(journal) = self.journal.clone() {
            if self.started {
                let mut j = journal.lock().unwrap();
                self.end(&mut j);
            }
        }
        if let Some(path) = self.reply_log.clone() {
            if self.status != 0 {
                self.write_reply(&path);
            }
        }
    }

    /// The finish record: status, outcome, reply bytes, SHA-256, token hash,
    /// timings and the base64 replay bytes while the whole reply is kept.
    ///
    /// Upstream: `request_trace.zig:104  fn end`.
    #[cfg(unix)]
    fn end(&self, j: &mut crate::request_journal::Journal) {
        let mut o = j.record("finish", Some(&self.id));
        o.insert("status".into(), json!(self.status));
        o.insert("stream".into(), json!(self.stream));
        let outcome = if self.quarantined {
            "quarantined"
        } else if self.failed {
            "failed"
        } else if !self.done {
            "cancelled"
        } else if self.status >= 400 {
            "refused"
        } else {
            "completed"
        };
        o.insert("outcome".into(), json!(outcome));
        o.insert("reply_bytes".into(), json!(self.size));
        let sha = self.sha.clone().finalize();
        o.insert("reply_sha256".into(), json!(hex_bytes(&sha)));
        o.insert(
            "token_sha256".into(),
            self.token_sha256
                .clone()
                .map_or(Value::Null, Value::String),
        );
        put_timing(&mut o, self.timing);
        if self.whole {
            o.insert(
                "reply_base64".into(),
                json!(crate::image_progress::base64_encode(&self.kept)),
            );
        }
        j.append(Value::Object(o));
    }

    /// The quarantine refusal, a 400 a client should not retry: logged and
    /// recorded as this request's reply.
    ///
    /// Upstream: `request_trace.zig:135  pub fn refuse`. Returns the status
    /// and body the caller writes; the trace keeps the refusal as its reply.
    pub fn refuse(&mut self, id: &str) -> (u16, Value) {
        let body = json!({"error": {
            "message": QUARANTINE_MESSAGE,
            "type": "invalid_request_error",
            "code": "request_quarantined",
        }});
        crate::log::line(&crate::log::refused(id, QUARANTINE_MESSAGE));
        self.status = 400;
        self.keep_json(&body);
        self.capture(&body, "message");
        self.done = true;
        (400, body)
    }

    /// Whether the journal keeps reply bytes: false when the journal is off.
    fn keeping_journal(&self) -> bool {
        #[cfg(unix)]
        {
            self.journal.is_some()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    /// The one reply record this request appends; a refusal keeps its message
    /// only.
    ///
    /// Upstream: `request_trace.zig:102  fn writeReply`.
    fn write_reply(&self, path: &std::path::Path) {
        let m = self.timing;
        let prompt = m.map_or(self.prompt_tokens, |x| Some(x.prompt as i64));
        let cached = m.map_or(self.cached_tokens, |x| Some(x.cached as i64));
        let completion = m.map_or(self.completion_tokens, |x| {
            Some(x.completion as i64)
        });
        let text = String::from_utf8_lossy(&self.text).into_owned();
        let reasoning = if self.have_reasoning {
            Some(String::from_utf8_lossy(&self.reasoning).into_owned())
        } else {
            None
        };
        let reply = Reply {
            id: &self.id,
            status: self.status,
            stream: self.stream,
            finish_reason: self.finish_reason.as_deref(),
            text: &text,
            reasoning: reasoning.as_deref(),
            prompt_tokens: prompt,
            cached_tokens: cached,
            completion_tokens: completion,
            queue_ms: m.map(|x| x.queue_ms),
            ttft_ms: m.and_then(|x| x.ttft_ms),
            decode_tps: m.map(|x| x.decode_tps),
            truncated: self.cut,
            error_message: self.error_message.as_deref(),
        };
        request_log::append_reply(path, &reply, request_log::FILE_LIMIT);
    }

    fn keep(&mut self, bytes: &[u8]) {
        if !self.keeping_journal() {
            return;
        }
        self.sha.update(bytes);
        self.size += bytes.len();
        if !self.whole {
            return;
        }
        if self.kept.len() + bytes.len() > REPLY_LIMIT {
            self.whole = false;
            self.kept.clear();
            return;
        }
        self.kept.extend_from_slice(bytes);
    }

    fn keep_json(&mut self, value: &Value) {
        if !self.keeping_journal() {
            return;
        }
        let text = serde_json::to_string(value).unwrap_or_else(|_| "null".into());
        self.keep(text.as_bytes());
        if let Some(s) = value
            .get("tensorfold")
            .and_then(|r| r.get("token_sha256"))
            .and_then(Value::as_str)
        {
            self.token_sha256 = Some(s.to_string());
        }
    }

    /// What a reply payload carries for the reply record: the first choice's
    /// text, reasoning and finish reason.
    ///
    /// Upstream: `request_trace.zig:244  fn capture`.
    fn capture(&mut self, p: &Value, part: &str) {
        if self.reply_log.is_none() {
            return;
        }
        if let Some(m) = p
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
        {
            let kept = request_log::cut_to(m.as_bytes(), request_log::ERROR_LIMIT);
            self.error_message = Some(String::from_utf8_lossy(kept).into_owned());
        }
        if let Some(choices) = p.get("choices").and_then(Value::as_array) {
            for choice in choices {
                if choice.get("index").and_then(Value::as_i64).unwrap_or(0) != 0 {
                    continue;
                }
                if let Some(body) = choice.get(part).and_then(Value::as_object) {
                    if let Some(s) = body.get("content").and_then(Value::as_str) {
                        self.add_text(s);
                    }
                    if let Some(s) = body
                        .get("reasoning_content")
                        .or_else(|| body.get("reasoning"))
                        .and_then(Value::as_str)
                    {
                        self.have_reasoning = true;
                        self.add_reasoning(s);
                    }
                }
                // a legacy completion's text is its choice's, not a delta's
                // or a message's
                if let Some(s) = choice.get("text").and_then(Value::as_str) {
                    self.add_text(s);
                }
                if let Some(f) = choice.get("finish_reason").and_then(Value::as_str) {
                    self.finish_reason = Some(f.to_string());
                }
            }
        }
        if let Some(u) = p.get("usage") {
            self.usage(u);
        }
    }

    fn add_text(&mut self, bytes: &str) {
        if self.text.len() + self.reasoning.len() + bytes.len() > TEXT_LIMIT {
            let used = self.text.len() + self.reasoning.len();
            let kept = request_log::cut_to(bytes.as_bytes(), TEXT_LIMIT - used);
            self.text.extend_from_slice(kept);
            self.cut = true;
        } else {
            self.text.extend_from_slice(bytes.as_bytes());
        }
    }

    fn add_reasoning(&mut self, bytes: &str) {
        if self.text.len() + self.reasoning.len() + bytes.len() > TEXT_LIMIT {
            let used = self.text.len() + self.reasoning.len();
            let kept = request_log::cut_to(bytes.as_bytes(), TEXT_LIMIT - used);
            self.reasoning.extend_from_slice(kept);
            self.cut = true;
        } else {
            self.reasoning.extend_from_slice(bytes.as_bytes());
        }
    }

    /// The usage a payload reports, kept for when no generation timed this
    /// request.
    fn usage(&mut self, u: &Value) {
        if let Some(v) = u.get("prompt_tokens").and_then(Value::as_i64) {
            self.prompt_tokens = Some(v);
        }
        let cached = u
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .or_else(|| u.get("cached_tokens"));
        if let Some(v) = cached.and_then(Value::as_i64) {
            self.cached_tokens = Some(v);
        }
        if let Some(v) = u.get("completion_tokens").and_then(Value::as_i64) {
            self.completion_tokens = Some(v);
        }
    }
}

#[cfg(unix)]
fn hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

#[cfg(unix)]
fn hex_text(fp: &crate::request_journal::Fingerprint) -> String {
    hex_bytes(fp)
}

#[cfg(unix)]
fn put_timing(o: &mut Map<String, Value>, timing: Option<Timing>) {
    const KEYS: [&str; 6] = [
        "queue_ms",
        "ttft_ms",
        "decode_tps",
        "prompt_tokens",
        "cached_tokens",
        "completion_tokens",
    ];
    let Some(m) = timing else {
        for k in KEYS {
            o.insert(k.into(), Value::Null);
        }
        return;
    };
    o.insert("queue_ms".into(), json!(round1(m.queue_ms)));
    o.insert(
        "ttft_ms".into(),
        m.ttft_ms.map_or(Value::Null, |v| json!(round1(v))),
    );
    o.insert("decode_tps".into(), json!(round1(m.decode_tps)));
    o.insert("prompt_tokens".into(), json!(m.prompt));
    o.insert("cached_tokens".into(), json!(m.cached));
    o.insert("completion_tokens".into(), json!(m.completion));
}

#[cfg(unix)]
fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `request_journal_test.zig:74  test "request journal: whole and streamed replies keep their start, resolved seed and exact reply bytes"`.
    #[cfg(unix)]
    #[test]
    fn request_journal_whole_and_streamed_replies_keep_their_start_resolved_seed_and_exact_reply_bytes() {
        use crate::request_journal::Journal;
        for streamed in [false, true] {
            let path = journal_path("whole");
            let journal = Arc::new(Mutex::new(Journal::open(&path).unwrap()));
            let mut trace = Trace::with_journal("chatcmpl-1", None, Some(journal.clone()));
            let body = json!({"model": "m", "messages": [{"role": "user", "content": "hello"}], "temperature": 1, "max_tokens": 8, "seed": 1234});
            assert!(!trace.begin(&body, true, "alice"));
            let prompt = [1u32, 2, 3, 4];
            let request = tensorfold_engine::Request {
                prompt: &prompt,
                max_tokens: 8,
                drafts: false,
                sampling: Some(tensorfold_engine::Sampling {
                    seed: 1234,
                    temperature: 1.0,
                    top_p: 0.95,
                    top_k: 20,
                    min_p: 0.0,
                }),
                ..tensorfold_engine::Request::default()
            };
            trace.prepared(&request, false, None);
            let reply = json!({"choices":[{"index":0,"message":{"role":"assistant","content":"1234"}}],"tensorfold":{"token_sha256":"abc"}});
            let mut expected = Vec::new();
            if streamed {
                trace.open();
                let chunk = json!({"choices":[{"index":0,"delta":{"content":"1234"}}],"tensorfold":{"token_sha256":"abc"}});
                trace.event(Some(&chunk));
                expected.extend_from_slice(b"data: ");
                expected.extend_from_slice(serde_json::to_string(&chunk).unwrap().as_bytes());
                expected.extend_from_slice(b"\n\n");
                trace.event(None);
                expected.extend_from_slice(b"data: [DONE]\n\n");
            } else {
                trace.reply(200, &reply);
                expected.extend_from_slice(serde_json::to_string(&reply).unwrap().as_bytes());
            }
            trace.finish();
            drop(journal);
            let records = journal_records(&path);
            let finish = records
                .iter()
                .rev()
                .find(|r| r["kind"] == "finish")
                .expect("finish");
            assert_eq!(finish["outcome"], "completed");
            assert_eq!(finish["stream"], streamed);
            let encoded = finish["reply_base64"].as_str().unwrap();
            assert_eq!(decode_base64(encoded), expected);
            assert_eq!(finish["token_sha256"], "abc");
            assert_eq!(finish["completion_tokens"], Value::Null);
            let start = records.iter().find(|r| r["kind"] == "start").unwrap();
            assert_eq!(start["path"], "/v1/chat/completions");
            assert_eq!(start["fingerprint"].as_str().unwrap().len(), 64);
            assert_eq!(start["seed"], 1234);
            let prepared = records.iter().find(|r| r["kind"] == "prepared").unwrap();
            assert_eq!(prepared["seed"], 1234);
            assert_eq!(prepared["prompt_tokens"], 4);
            assert_eq!(prepared["max_tokens"], 8);
            assert_eq!(prepared["drafts"], false);
            assert_eq!(prepared["thinking"], false);
            assert_eq!(prepared["reasoning_effort"], Value::Null);
        }
    }

    /// Upstream: `request_journal_test.zig:130  test "request journal: an unseeded request's drawn seed replays the same tokens..."` (start keeps no seed and the prepared record holds the resolved one).
    #[cfg(unix)]
    #[test]
    fn request_journal_start_keeps_no_seed_and_prepared_holds_the_resolved_one() {
        use crate::request_journal::Journal;
        let path = journal_path("seed");
        let journal = Arc::new(Mutex::new(Journal::open(&path).unwrap()));
        let mut trace = Trace::with_journal("chatcmpl-2", None, Some(journal.clone()));
        let body = json!({"model": "m", "messages": []});
        assert!(!trace.begin(&body, true, ""));
        let prompt = [7u32];
        let request = tensorfold_engine::Request {
            prompt: &prompt,
            sampling: Some(tensorfold_engine::Sampling { seed: 99, ..tensorfold_engine::Sampling::default() }),
            ..tensorfold_engine::Request::default()
        };
        trace.prepared(&request, true, Some("high"));
        trace.reply(200, &json!({"choices": []}));
        trace.finish();
        drop(journal);
        let records = journal_records(&path);
        let start = records.iter().find(|r| r["kind"] == "start").unwrap();
        assert_eq!(start["seed"], Value::Null);
        let prepared = records.iter().find(|r| r["kind"] == "prepared").unwrap();
        assert_eq!(prepared["seed"], 99);
        assert_eq!(prepared["thinking"], true);
        assert_eq!(prepared["reasoning_effort"], "high");
    }

    /// Upstream: `request_journal_test.zig:220  test "request journal: image and PDF data stay out, and the journal and its lock are owner-only"`.
    #[cfg(unix)]
    #[test]
    fn request_journal_image_and_pdf_data_stay_out_and_the_journal_and_its_lock_are_owner_only() {
        use crate::request_journal::Journal;
        use std::os::unix::fs::PermissionsExt as _;
        let path = journal_path("redact");
        let dir = std::path::Path::new(&path).parent().unwrap();
        let journal = Arc::new(Mutex::new(Journal::open(&path).unwrap()));
        let mut trace = Trace::with_journal("chatcmpl-3", None, Some(journal.clone()));
        let body = json!({"model":"m","messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"https://example.test/private.png"}},
            {"type":"file","file":{"filename":"a.pdf","file_data":"SECRET-PDF"}}
        ]}]});
        assert!(!trace.begin(&body, true, "alice"));
        trace.reply(200, &json!({"choices": []}));
        trace.finish();
        drop(journal);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("private.png") && !raw.contains("SECRET-PDF"));
        assert!(raw.contains("a.pdf") && raw.contains("<redacted>"));
        assert!(!raw.contains("alice"));
        for name in ["requests.jsonl", "requests.jsonl.lock"] {
            let mode = std::fs::metadata(dir.join(name)).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "{name}");
        }
    }

    /// Upstream: `request_journal_test.zig:249  test "request journal: a request in flight at two crashes is refused after restart, for its own key only"` (the trace's quarantine refusal).
    #[cfg(unix)]
    #[test]
    fn request_journal_a_request_in_flight_at_two_crashes_is_refused_for_its_own_key_only() {
        use crate::request_journal::Journal;
        let path = journal_path("crash");
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hello"}], "seed": 9});
        for _ in 0..2 {
            let journal = Arc::new(Mutex::new(Journal::open(&path).unwrap()));
            let mut left = Trace::with_journal("chatcmpl-left", None, Some(journal.clone()));
            assert!(!left.begin(&body, true, "alice"));
            // the process dies without finish: the start stays open in the journal
            drop(journal);
        }
        let journal = Arc::new(Mutex::new(Journal::open(&path).unwrap()));
        let mut refused = Trace::with_journal("chatcmpl-4", None, Some(journal.clone()));
        assert!(refused.begin(&body, true, "alice"));
        let (status, payload) = refused.refuse("chatcmpl-4");
        refused.finish();
        assert_eq!(status, 400);
        assert_eq!(payload["error"]["code"], "request_quarantined");
        assert_eq!(payload["error"]["message"], QUARANTINE_MESSAGE);
        let mut bob = Trace::with_journal("chatcmpl-5", None, Some(journal.clone()));
        assert!(!bob.begin(&body, true, "bob"));
        bob.reply(200, &json!({"choices": []}));
        bob.finish();
        let mut other = Trace::with_journal("chatcmpl-6", None, Some(journal.clone()));
        assert!(!other.begin(&json!({"model":"m","seed":10}), true, "alice"));
        other.reply(200, &json!({"choices": []}));
        other.finish();
        journal.lock().unwrap().stopped();
        drop(journal);
        let records = journal_records(&path);
        let finishes: Vec<&Value> = records.iter().filter(|r| r["kind"] == "finish").collect();
        let quarantined = finishes.iter().find(|r| r["outcome"] == "quarantined").expect("quarantined finish");
        assert_eq!(quarantined["status"], 400);
        assert!(quarantined.get("reply_base64").is_some());
        assert_eq!(
            finishes.iter().filter(|r| r["outcome"] == "completed").count(),
            2
        );
    }

    /// Port-added: with no journal attached [Trace::begin] keeps the request
    /// running as without one; a streamed refusal/error records `failed` or
    /// `cancelled` outcomes and a missing finish leaves no finish record.
    #[cfg(unix)]
    #[test]
    fn request_journal_off_and_unfinished_outcomes() {
        use crate::request_journal::Journal;
        let mut off = Trace::new("x", None);
        assert!(!off.begin(&json!({"model": "m"}), true, ""));
        off.reply(200, &json!({"choices": []}));
        off.finish();
        assert_eq!(off.status, 200);

        let path = journal_path("outcomes");
        let journal = Arc::new(Mutex::new(Journal::open(&path).unwrap()));
        let mut failed = Trace::with_journal("chatcmpl-failed", None, Some(journal.clone()));
        assert!(!failed.begin(&json!({"model": "m"}), false, ""));
        failed.open();
        failed.event(Some(&json!({"error": {"message": "boom"}})));
        failed.event(None);
        failed.finish();
        let mut cancelled = Trace::with_journal("chatcmpl-cancelled", None, Some(journal.clone()));
        assert!(!cancelled.begin(&json!({"model": "m"}), true, ""));
        cancelled.open();
        cancelled.finish();
        let mut refused = Trace::with_journal("chatcmpl-refused", None, Some(journal.clone()));
        assert!(!refused.begin(&json!({"model": "m"}), true, ""));
        refused.reply(400, &json!({"error": {"message": "bad"}}));
        refused.finish();
        drop(journal);
        let records = journal_records(&path);
        let outcomes: Vec<&str> = records
            .iter()
            .filter(|r| r["kind"] == "finish")
            .map(|r| r["outcome"].as_str().unwrap())
            .collect();
        assert_eq!(outcomes, ["failed", "cancelled", "refused"]);
        let failed_finish = records.iter().find(|r| r["kind"] == "finish" && r["id"] == "chatcmpl-failed").unwrap();
        assert_eq!(failed_finish["stream"], true);
    }

    /// Upstream: `request_trace.zig:104`'s end record timing and token fields; port-added walk over the record shape.
    #[cfg(unix)]
    #[test]
    fn request_journal_finish_carries_timings_and_rounds_to_one_decimal() {
        use crate::request_journal::Journal;
        let path = journal_path("timing");
        let journal = Arc::new(Mutex::new(Journal::open(&path).unwrap()));
        let mut trace = Trace::with_journal("chatcmpl-t", None, Some(journal.clone()));
        assert!(!trace.begin(&json!({"model": "m"}), true, ""));
        trace.timed(Timed {
            queued_s: 0.00124,
            ttft_s: Some(0.00346),
            decode_tps: 56.74,
            prompt_tokens: 7,
            cached_tokens: 2,
            completion_tokens: 3,
        });
        trace.timed(Timed {
            queued_s: 0.002,
            ttft_s: None,
            decode_tps: 10.0,
            prompt_tokens: 1,
            cached_tokens: 1,
            completion_tokens: 4,
        });
        trace.reply(200, &json!({"choices": [{"index": 0, "message": {"content": "ok"}, "finish_reason": "stop"}]}));
        trace.finish();
        drop(journal);
        let records = journal_records(&path);
        let finish = records.iter().find(|r| r["kind"] == "finish").unwrap();
        assert_eq!(finish["queue_ms"], 2.0);
        assert_eq!(finish["ttft_ms"], Value::Null);
        assert_eq!(finish["decode_tps"], 10.0);
        assert_eq!(finish["prompt_tokens"], 8);
        assert_eq!(finish["cached_tokens"], 3);
        assert_eq!(finish["completion_tokens"], 7);
        assert_eq!(finish["reply_bytes"].as_u64().unwrap() as usize, trace.size);
    }

    #[cfg(unix)]
    fn journal_path(name: &str) -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tf-trace-journal-{name}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("requests.jsonl").to_string_lossy().into_owned()
    }

    #[cfg(unix)]
    fn journal_records(path: &str) -> Vec<Value> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter(|line| !line.is_empty())
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()
    }

    #[cfg(unix)]
    fn decode_base64(encoded: &str) -> Vec<u8> {
        const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = Vec::new();
        let bytes: Vec<u8> = encoded.bytes().filter(|b| *b != b'=').collect();
        let mut acc = 0u32;
        let mut bits = 0u32;
        for b in bytes {
            let v = TABLE.iter().position(|x| *x == b).expect("base64") as u32;
            acc = (acc << 6) | v;
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push(((acc >> bits) & 0xff) as u8);
            }
        }
        out
    }

    fn tmp_dir(name: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tf-trace-{name}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn only(path: &std::path::Path) -> Value {
        let text = std::fs::read_to_string(path).unwrap();
        let mut lines = text.lines();
        let line = lines.next().expect("one record");
        assert!(lines.next().is_none(), "extra record");
        serde_json::from_str(line).unwrap()
    }

    /// Upstream: `request_log_replies_test.zig:70  test "request log replies: off, a whole reply through the trace writes no file"`.
    #[test]
    fn request_log_replies_off_a_whole_reply_through_the_trace_writes_no_file() {
        let mut trace = Trace::new("chatcmpl-abc", None);
        trace.reply(
            200,
            &json!({"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}]}),
        );
        trace.finish();
        assert_eq!(trace.status, 200);
    }

    /// Upstream: `request_log_replies_test.zig:83  test "request log replies: a whole JSON reply records its id, outcome, usage and timings"`.
    #[cfg(unix)]
    #[test]
    fn request_log_replies_a_whole_json_reply_records_its_id_outcome_usage_and_timings() {
        let dir = tmp_dir("whole");
        let path = dir.join("whole.jsonl");
        let mut trace = Trace::new("chatcmpl-abc", Some(path.clone()));
        trace.timed(Timed {
            queued_s: 0.0012,
            ttft_s: Some(0.0034),
            decode_tps: 56.7,
            prompt_tokens: 7,
            cached_tokens: 2,
            completion_tokens: 3,
        });
        let whole = json!({
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello", "reasoning_content": "because"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3}
        });
        trace.reply(200, &whole);
        trace.finish();
        let r = only(&path);
        assert_eq!(r["type"], "reply");
        assert_eq!(r["id"], "chatcmpl-abc");
        assert_eq!(r["status"], 200);
        assert_eq!(r["stream"], false);
        assert_eq!(r["finish_reason"], "stop");
        assert_eq!(r["text"], "hello");
        assert_eq!(r["reasoning"], "because");
        assert_eq!(r["usage"]["prompt_tokens"], 7);
        assert_eq!(r["usage"]["cached_tokens"], 2);
        assert_eq!(r["usage"]["completion_tokens"], 3);
        assert!((r["timings"]["queue_ms"].as_f64().unwrap() - 1.2).abs() < 0.001);
        assert!((r["timings"]["ttft_ms"].as_f64().unwrap() - 3.4).abs() < 0.001);
        assert!((r["timings"]["decode_tps"].as_f64().unwrap() - 56.7).abs() < 0.001);
        assert_eq!(r["truncated"], false);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `request_log_replies_test.zig:118  test "request log replies: an SSE reply writes exactly one line, after every delta"`.
    #[cfg(unix)]
    #[test]
    fn request_log_replies_an_sse_reply_writes_exactly_one_line_after_every_delta() {
        let dir = tmp_dir("sse");
        let path = dir.join("sse.jsonl");
        let mut trace = Trace::new("chatcmpl-abc", Some(path.clone()));
        trace.open();
        trace.event(Some(&json!({"choices":[{"index":0,"delta":{"content":"he"},"finish_reason":null}]})));
        trace.event(Some(&json!({"choices":[{"index":0,"delta":{"content":"llo","reasoning_content":"think"},"finish_reason":null}]})));
        trace.event(Some(&json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"prompt_tokens_details":{"cached_tokens":1},"completion_tokens":2}})));
        trace.event(None);
        trace.finish();
        let r = only(&path);
        assert_eq!(r["type"], "reply");
        assert_eq!(r["stream"], true);
        assert_eq!(r["finish_reason"], "stop");
        assert_eq!(r["text"], "hello");
        assert_eq!(r["reasoning"], "think");
        assert_eq!(r["usage"]["prompt_tokens"], 5);
        assert_eq!(r["usage"]["cached_tokens"], 1);
        assert_eq!(r["usage"]["completion_tokens"], 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `request_log_replies_test.zig:149  test "request log replies: a legacy completion's choices[].text is recorded, whole and streamed"`.
    #[cfg(unix)]
    #[test]
    fn request_log_replies_a_legacy_completions_choices_text_is_recorded_whole_and_streamed() {
        let dir = tmp_dir("completion");
        let whole_path = dir.join("completion.jsonl");
        let mut whole_trace = Trace::new("chatcmpl-abc", Some(whole_path.clone()));
        whole_trace.reply(
            200,
            &json!({"choices":[{"text":"hi","finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":1}}),
        );
        whole_trace.finish();
        let r = only(&whole_path);
        assert_eq!(r["text"], "hi");
        assert_eq!(r["finish_reason"], "stop");
        let stream_path = dir.join("completion_stream.jsonl");
        let mut stream_trace = Trace::new("chatcmpl-abc", Some(stream_path.clone()));
        stream_trace.open();
        stream_trace.event(Some(&json!({"choices":[{"text":"hi","index":0}]})));
        stream_trace.event(None);
        stream_trace.finish();
        let s = only(&stream_path);
        assert_eq!(s["text"], "hi");
        assert_eq!(s["stream"], true);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `request_log_replies_test.zig:181  test "request log replies: a 400 refusal records its status and message, no text"`.
    #[cfg(unix)]
    #[test]
    fn request_log_replies_a_400_refusal_records_its_status_and_message_no_text() {
        let dir = tmp_dir("refused");
        let path = dir.join("refused.jsonl");
        let mut trace = Trace::new("chatcmpl-abc", Some(path.clone()));
        trace.reply(
            400,
            &json!({"error":{"message":"model does not exist","type":"invalid_request_error"}}),
        );
        trace.finish();
        let r = only(&path);
        assert_eq!(r["type"], "reply");
        assert_eq!(r["status"], 400);
        assert_eq!(r["error"], "model does not exist");
        assert!(r.get("text").is_none() && r.get("usage").is_none() && r.get("timings").is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `request_log_replies_test.zig:202  test "request log replies: text past 256 KiB is recorded truncated"`.
    #[cfg(unix)]
    #[test]
    fn request_log_replies_text_past_256_kib_is_recorded_truncated() {
        let dir = tmp_dir("truncated");
        let path = dir.join("truncated.jsonl");
        let big = "a".repeat(200 << 10);
        let chunk = json!({"choices":[{"index":0,"delta":{"content": big},"finish_reason":null}]});
        let mut trace = Trace::new("chatcmpl-abc", Some(path.clone()));
        trace.open();
        trace.event(Some(&chunk));
        trace.event(Some(&chunk));
        trace.event(None);
        trace.finish();
        let r = only(&path);
        assert_eq!(r["truncated"], true);
        assert_eq!(r["text"].as_str().unwrap().len(), TEXT_LIMIT);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `request_log_replies_test.zig:228  test "request log replies: text truncation keeps a UTF-8 boundary through the trace"`.
    #[cfg(unix)]
    #[test]
    fn request_log_replies_text_truncation_keeps_a_utf8_boundary_through_the_trace() {
        let dir = tmp_dir("utf8");
        let path = dir.join("truncated_utf8.jsonl");
        let mut text = String::from("a");
        text.push_str(&"\u{00e9}".repeat(TEXT_LIMIT / 2));
        text.push('b');
        let chunk = json!({"choices":[{"index":0,"delta":{"content": text}}]});
        let mut trace = Trace::new("chatcmpl-abc", Some(path.clone()));
        trace.open();
        trace.event(Some(&chunk));
        trace.event(None);
        trace.finish();
        let r = only(&path);
        assert_eq!(r["truncated"], true);
        let kept = r["text"].as_str().unwrap();
        assert!(kept.len() <= TEXT_LIMIT);
        assert!(std::str::from_utf8(kept.as_bytes()).is_ok());
        assert!(!kept.contains('\u{fffd}'));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `request_log_replies_test.zig:514  test "request log replies: a refusal message through the trace is cut on a UTF-8 boundary"`.
    #[cfg(unix)]
    #[test]
    fn request_log_replies_a_refusal_message_through_the_trace_is_cut_on_a_utf8_boundary() {
        let dir = tmp_dir("refusal_utf8");
        let path = dir.join("trace_utf8.jsonl");
        let mut msg = String::from("a");
        while msg.len() + 2 <= request_log::ERROR_LIMIT {
            msg.push('\u{00e9}');
        }
        msg.push('b');
        let mut trace = Trace::new("chatcmpl-abc", Some(path.clone()));
        trace.reply(400, &json!({"error":{"message": msg}}));
        trace.finish();
        let got = only(&path)["error"].as_str().unwrap().to_string();
        assert!(std::str::from_utf8(got.as_bytes()).is_ok());
        assert!(got.len() <= request_log::ERROR_LIMIT);
        assert!(!got.contains('\u{fffd}'));
        std::fs::remove_dir_all(&dir).ok();
    }
}
