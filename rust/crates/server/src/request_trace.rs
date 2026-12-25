//! One request's reply capture and reply-log record: the reply's id, status,
//! text, reasoning, usage, timings and outcome as `request_log` writes them.
//!
//! Port of the reply-log wrapper half of `zig/src/server/request_trace.zig`
//! (324 lines). The request journal wrapper (starts, prepared settings,
//! base64 replay bytes) remains a documented gap; this module mirrors the
//! upstream `request_log_replies_test.zig` trace walks that write reply
//! records.

use crate::request_log::{self, Reply};
use serde_json::Value;
use sha2::{Digest as _, Sha256};
use std::path::PathBuf;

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
    pub id: String,
    pub status: u16,
    pub stream: bool,
    pub done: bool,
    pub failed: bool,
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

impl Trace {
    /// A trace for `id`, writing its reply record to `reply_log` when on.
    #[must_use]
    pub fn new(id: &str, reply_log: Option<PathBuf>) -> Trace {
        Trace {
            id: id.to_string(),
            status: 0,
            stream: false,
            done: false,
            failed: false,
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

    /// A generation's measures, as the done log line reports them.
    ///
    /// Upstream: `request_trace.zig:43  pub fn timed`.
    pub fn timed(&mut self, r: Timed) {
        if self.reply_log.is_none() {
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

    /// The finish: writes the one reply record once the reply has gone.
    ///
    /// Upstream: `request_trace.zig:96  pub fn finish`.
    pub fn finish(&mut self) {
        if let Some(path) = self.reply_log.clone() {
            if self.status != 0 {
                self.write_reply(&path);
            }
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
        if self.reply_log.is_none() {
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
        if self.reply_log.is_none() {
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
