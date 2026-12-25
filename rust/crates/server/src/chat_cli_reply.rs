//! One streamed chat reply as its bytes arrive, however reads cut them: answer
//! and reasoning pieces, finish, error.
//!
//! Port of `zig/src/server/chat_cli_reply.zig` (312 lines).

use crate::benchmark_sse;
use crate::json_parse;
use serde_json::Value;

/// Upstream: `chat_cli_reply.zig:8  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Content,
    Reasoning,
}

/// Where each piece goes as it arrives; a failed write stops the reply.
///
/// Upstream: `chat_cli_reply.zig:11  pub const Sink`.
pub trait Sink {
    fn piece(&mut self, kind: Kind, text: &str) -> Result<(), Failure>;
}

/// Upstream: `chat_cli_reply.zig:13  pub const Failure`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    InvalidStream,
    WriteFailed,
    OutOfMemory,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Failure::InvalidStream => "InvalidStream",
            Failure::WriteFailed => "WriteFailed",
            Failure::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for Failure {}

/// The bytes one line of a server's error keeps on a terminal.
const ERROR_LIMIT: usize = 2000;

/// Upstream: `chat_cli_reply.zig:18  pub const Reply`.
pub struct Reply<S: Sink> {
    pub sink: S,
    pub secrets: Vec<String>,
    answer_stream: StreamState,
    reason_stream: StreamState,
    pending: Vec<u8>,
    frames: benchmark_sse::Frames,
    /// The answer so far: what a kept turn holds.
    pub content: String,
    /// Reasoning arrived, shown or not.
    pub reasoned: bool,
    pub finish: Option<String>,
    /// An error event's message, cleaned for a terminal.
    pub failure: Option<String>,
    pub done: bool,
}

#[derive(Default)]
struct StreamState {
    pending: String,
    transformed: String,
}

impl<S: Sink> Reply<S> {
    pub fn new(sink: S, secrets: &[&str]) -> Reply<S> {
        Reply::with_secrets(sink, secrets.iter().map(|s| (*s).to_string()).collect())
    }

    pub fn with_secrets(sink: S, secrets: Vec<String>) -> Reply<S> {
        Reply {
            sink,
            secrets,
            answer_stream: StreamState::default(),
            reason_stream: StreamState::default(),
            pending: Vec::new(),
            frames: benchmark_sse::Frames::default(),
            content: String::new(),
            reasoned: false,
            finish: None,
            failure: None,
            done: false,
        }
    }

    /// Redact a final ambiguous credential prefix after the stream stops.
    ///
    /// Upstream: `chat_cli_reply.zig:44  pub fn end`.
    pub fn end(&mut self) -> Result<(), Failure> {
        self.flush(Kind::Reasoning);
        self.flush(Kind::Content);
        Ok(())
    }

    fn stream_mut(&mut self, kind: Kind) -> &mut StreamState {
        if kind == Kind::Content {
            &mut self.answer_stream
        } else {
            &mut self.reason_stream
        }
    }

    fn redacted(&mut self, kind: Kind, text: &str) -> Result<Option<String>, Failure> {
        let (state, secrets) = if kind == Kind::Content {
            (&mut self.answer_stream, &self.secrets)
        } else {
            (&mut self.reason_stream, &self.secrets)
        };
        let secret_refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        let whole = if state.pending.is_empty() {
            text.to_string()
        } else {
            format!("{}{text}", state.pending)
        };
        let cleaned = benchmark_sse::sanitize_stream(&whole);
        let got = benchmark_sse::redact_piece(&cleaned.text, &secret_refs);
        state.pending = if got.rest.is_empty() && cleaned.rest.is_empty() {
            String::new()
        } else {
            format!("{}{}", got.rest, cleaned.rest)
        };
        let candidate = if state.transformed.is_empty() {
            got.text
        } else {
            format!("{}{}", state.transformed, got.text)
        };
        let checked = benchmark_sse::contained_piece(&candidate, &secret_refs);
        state.transformed = checked.rest;
        Ok(checked.emit)
    }

    fn flush(&mut self, kind: Kind) {
        // Unresolved source or transformed suffixes are consumed, never replaced by an unchecked marker.
        let state = self.stream_mut(kind);
        state.pending.clear();
        state.transformed.clear();
    }

    /// Bytes as they were read: whole lines are handled now, a cut line waits for the rest.
    ///
    /// Upstream: `chat_cli_reply.zig:63  pub fn feed`.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<(), Failure> {
        let mut rest = bytes;
        while !self.done {
            let Some(nl) = rest.iter().position(|b| *b == b'\n') else {
                if self.pending.len() + rest.len() > benchmark_sse::MAX_EVENT + 2 {
                    return Err(Failure::InvalidStream);
                }
                self.pending.extend_from_slice(rest);
                return Ok(());
            };
            let whole = &rest[..=nl];
            rest = &rest[nl + 1..];
            if self.pending.is_empty() {
                self.line(whole)?;
                continue;
            }
            self.pending.extend_from_slice(whole);
            let line = std::mem::take(&mut self.pending);
            self.line(&line)?;
        }
        Ok(())
    }

    /// The reply ended as a reply should: ``[DONE]``, or a finish reason before the stream closed.
    ///
    /// Upstream: `chat_cli_reply.zig:92  pub fn complete`.
    pub fn complete(&self) -> bool {
        self.failure.is_none() && (self.done || self.finish.is_some())
    }

    fn line(&mut self, with_newline: &[u8]) -> Result<(), Failure> {
        let Some(data) = self
            .frames
            .line(with_newline)
            .map_err(|_| Failure::InvalidStream)?
        else {
            return Ok(());
        };
        self.event(&data)
    }

    fn event(&mut self, data: &[u8]) -> Result<(), Failure> {
        let trimmed = trim_bytes(data, b" \t\r\n");
        if trimmed == b"[DONE]" {
            self.done = true;
            return Ok(());
        }
        let chunk = json_parse::parse_text(data).map_err(|_| Failure::InvalidStream)?;
        if !chunk.is_object() {
            return Err(Failure::InvalidStream);
        }
        if let Some(e) = crate::json::field(&chunk, "error") {
            self.flush(Kind::Reasoning);
            self.flush(Kind::Content);
            self.failure = Some(error_text(e, &self.secrets));
            return Ok(());
        }
        let Some(choices) = chunk.get("choices") else {
            return Ok(()); // a usage event carries none
        };
        let Some(choices) = choices.as_array() else {
            return Ok(());
        };
        let Some(choice) = choices.first() else {
            return Ok(());
        };
        if let Some(delta) = choice.get("delta") {
            if delta.is_object() {
                let thought = crate::json::str_field(delta, "reasoning_content")
                    .or_else(|| crate::json::str_field(delta, "reasoning"));
                if let Some(t) = thought {
                    if !t.is_empty() {
                        self.reasoned = true;
                        if let Some(safe) = self.redacted(Kind::Reasoning, t)? {
                            if !safe.is_empty() {
                                self.sink.piece(Kind::Reasoning, &safe)?;
                            }
                        }
                    }
                }
                if let Some(c) = crate::json::str_field(delta, "content") {
                    if !c.is_empty() {
                        if let Some(safe) = self.redacted(Kind::Content, c)? {
                            self.content.push_str(&safe);
                            if !safe.is_empty() {
                                self.sink.piece(Kind::Content, &safe)?;
                            }
                        }
                    }
                }
            }
        }
        if let Some(f) = crate::json::field(choice, "finish_reason") {
            if let Some(s) = f.as_str() {
                self.finish = Some(s.to_string());
            }
        }
        Ok(())
    }
}

fn trim_bytes<'a>(s: &'a [u8], chars: &[u8]) -> &'a [u8] {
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

/// An error event's ``message`` sanitized before matching and contained after every transformation.
///
/// Upstream: `chat_cli_reply.zig:136  fn errorText`.
fn error_text(e: &Value, secrets: &[String]) -> String {
    let text = crate::json::str_field(e, "message")
        .or_else(|| e.as_str())
        .unwrap_or("the server reported an error without a message");
    let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
    benchmark_sse::clean_contained(text, &refs, ERROR_LIMIT)
        .unwrap_or_else(|| tensorfold_core::credential::WITHHELD.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Seen {
        text: String,
    }

    impl Sink for Seen {
        fn piece(&mut self, kind: Kind, text: &str) -> Result<(), Failure> {
            self.text
                .push_str(if kind == Kind::Reasoning { "<r>" } else { "<c>" });
            self.text.push_str(text);
            Ok(())
        }
    }

    const CONTENT_EVENT: &str = "data: {\"id\": \"x\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"Hel\"}, \"finish_reason\": null}]}\n\n";
    const STREAM_BYTES: &str = concat!(
        ": keepalive\n\n",
        "data: {\"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"reasoning_content\": \"The user greets.\"}}]}\n\n",
        "data: {\"id\": \"x\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"Hel\"}, \"finish_reason\": null}]}\n\n",
        "data: {\"choices\": [{\"index\": 0, \"delta\": {\"content\": \"lo \\u00e9\\n\"}}]}\r\n\r\n",
        "data: {\"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"stop\"}], \"tensorfold\": {\"tokens_per_second\": 1.0}}\n\n",
        "data: {\"choices\": [], \"usage\": {\"prompt_tokens\": 3, \"completion_tokens\": 4}}\n\n",
        "data: [DONE]\n\n",
        "data: {\"choices\": [{\"index\": 0, \"delta\": {\"content\": \"after the end\"}}]}\n\n",
    );

    fn play_cut(cut: usize, step: usize) {
        let mut r = Reply::new(Seen::default(), &[]);
        r.feed(&STREAM_BYTES.as_bytes()[..cut]).unwrap();
        let mut at = cut;
        while at < STREAM_BYTES.len() {
            let next = (at + step).min(STREAM_BYTES.len());
            r.feed(&STREAM_BYTES.as_bytes()[at..next]).unwrap();
            at = next;
        }
        assert_eq!(
            r.sink.text,
            "<r>The user greets.<c>Hel<c>lo \u{e9}\n"
        );
        assert_eq!(r.content, "Hello \u{e9}\n");
        assert_eq!(r.finish.as_deref(), Some("stop"));
        assert!(r.done && r.complete() && r.failure.is_none() && r.reasoned);
    }

    /// Upstream: `chat_cli_reply.zig:182  test "chat CLI: a stream's
    /// reasoning and answer pieces, finish and [DONE], with reads cut at every byte"`.
    #[test]
    fn chat_cli_a_streams_reasoning_and_answer_pieces_finish_and_done_with_reads_cut_at_every_byte() {
        for cut in 0..=STREAM_BYTES.len() {
            play_cut(cut, STREAM_BYTES.len());
        }
        play_cut(0, 1);
        play_cut(3, 7);
    }

    /// Upstream: `chat_cli_reply.zig:188  test "chat CLI: an error event's
    /// message is kept, cleaned for a terminal, and the reply is not complete"`.
    #[test]
    fn chat_cli_an_error_events_message_is_kept_cleaned_for_a_terminal_and_the_reply_is_not_complete() {
        let mut r = Reply::new(Seen::default(), &[]);
        r.feed(
            format!(
                "{CONTENT_EVENT}data: {{\"error\": {{\"message\": \"This server's maximum context length is 8 tokens\\u001b[2J\", \"type\": \"invalid_request_error\"}}}}\n\ndata: [DONE]\n\n"
            )
            .as_bytes(),
        )
        .unwrap();
        assert_eq!(
            r.failure.as_deref(),
            Some("This server's maximum context length is 8 tokens")
        );
        assert!(r.done && !r.complete());
        let mut plain = Reply::new(Seen::default(), &[]);
        plain
            .feed(b"data: {\"error\": \"overloaded\"}\n\n")
            .unwrap();
        assert_eq!(plain.failure.as_deref(), Some("overloaded"));
        let mut bare = Reply::new(Seen::default(), &[]);
        bare.feed(b"data: {\"error\": {\"code\": 500}}\n\n")
            .unwrap();
        assert_eq!(
            bare.failure.as_deref(),
            Some("the server reported an error without a message")
        );
    }

    /// Upstream: `chat_cli_reply.zig:205  test "chat CLI: a stream that ends
    /// early, an event that is not JSON and an endless line are told apart"`.
    #[test]
    fn chat_cli_a_stream_that_ends_early_an_event_that_is_not_json_and_an_endless_line_are_told_apart() {
        let mut cut = Reply::new(Seen::default(), &[]);
        cut.feed(CONTENT_EVENT.as_bytes()).unwrap();
        assert!(!cut.complete());
        let mut finished = Reply::new(Seen::default(), &[]);
        finished
            .feed(b"data: {\"choices\": [{\"index\": 0, \"delta\": {\"reasoning\": \"r\"}, \"finish_reason\": \"length\"}]}\n\n")
            .unwrap();
        assert!(finished.complete() && !finished.done && finished.reasoned && finished.content.is_empty());
        assert_eq!(finished.finish.as_deref(), Some("length"));
        let mut broken = Reply::new(Seen::default(), &[]);
        assert_eq!(
            broken.feed(b"data: {\"choices\": [\n\n"),
            Err(Failure::InvalidStream)
        );
        let mut long = Reply::new(Seen::default(), &[]);
        let filler = vec![b'x'; benchmark_sse::MAX_EVENT];
        long.feed(b"data: ").unwrap();
        assert_eq!(long.feed(&filler), Err(Failure::InvalidStream));
    }

    fn content_delta(content: &str) -> String {
        format!(
            "data: {{\"choices\": [{{\"index\": 0, \"delta\": {{\"content\": \"{content}\"}}, \"finish_reason\": null}}]}}\n\n"
        )
    }

    const FINISHING_EVENTS: &str = "data: {\"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"stop\"}]}\n\ndata: [DONE]\n\n";

    /// Upstream: `chat_cli_reply.zig:233  test "chat CLI: KR69 source prefixes
    /// stay out of terminal and history across SSE events"`.
    #[test]
    fn chat_cli_kr69_source_prefixes_stay_out_of_terminal_and_history_across_sse_events() {
        for (held, continuation) in [
            ("abcd", "X"),
            ("abc%64", "X"),
            ("abc%2564", "X"),
        ] {
            let mut r = Reply::new(Seen::default(), &["abcde"]);
            r.feed(content_delta(held).as_bytes()).unwrap();
            assert_eq!(r.sink.text, "");
            assert_eq!(r.content, "");
            r.feed(content_delta(continuation).as_bytes()).unwrap();
            r.feed(FINISHING_EVENTS.as_bytes()).unwrap();
            r.end().unwrap();
            assert_eq!(r.sink.text, "<c>X");
            assert_eq!(r.content, "X");
            assert!(r.complete());
        }
    }

    /// Upstream: `chat_cli_reply.zig:257  test "chat CLI: an invalidated percent
    /// escape releases its complete safe text across SSE events"`.
    #[test]
    fn chat_cli_an_invalidated_percent_escape_releases_its_complete_safe_text_across_sse_events() {
        let mut r = Reply::new(Seen::default(), &["abcde"]);
        r.feed(content_delta("abc%6").as_bytes()).unwrap();
        assert_eq!(r.sink.text, "");
        assert_eq!(r.content, "");
        r.feed(content_delta("X").as_bytes()).unwrap();
        r.feed(FINISHING_EVENTS.as_bytes()).unwrap();
        r.end().unwrap();
        assert_eq!(r.sink.text, "<c>abc%6X");
        assert_eq!(r.content, "abc%6X");
        assert!(r.complete());
    }

    /// Upstream: `chat_cli_reply.zig:274  test "chat CLI: KR69 transformed
    /// prefixes stay out of terminal and history across SSE events"`.
    #[test]
    fn chat_cli_kr69_transformed_prefixes_stay_out_of_terminal_and_history_across_sse_events() {
        let mut r = Reply::new(Seen::default(), &["token", "[redacted]-suffix"]);
        r.feed(content_delta("token").as_bytes()).unwrap();
        assert_eq!(r.sink.text, "");
        assert_eq!(r.content, "");
        r.feed(content_delta("X").as_bytes()).unwrap();
        r.feed(FINISHING_EVENTS.as_bytes()).unwrap();
        r.end().unwrap();
        assert_eq!(r.sink.text, "<c>X");
        assert_eq!(r.content, "X");
        assert!(r.complete());
    }

    /// Upstream: `chat_cli_reply.zig:291  test "chat CLI: KR69 bytewise JSON
    /// reads cannot release a prefix and safe replies commit"`.
    #[test]
    fn chat_cli_kr69_bytewise_json_reads_cannot_release_a_prefix_and_safe_replies_commit() {
        let mut cut = Reply::new(Seen::default(), &["abcde"]);
        let bytes = format!("{}{FINISHING_EVENTS}", content_delta("abcdX"));
        for i in 0..bytes.len() {
            cut.feed(&bytes.as_bytes()[i..i + 1]).unwrap();
        }
        cut.end().unwrap();
        assert_eq!(cut.sink.text, "<c>X");
        assert_eq!(cut.content, "X");
        assert!(cut.complete());

        let mut safe = Reply::new(Seen::default(), &["abcde"]);
        safe.feed(content_delta("whole response").as_bytes()).unwrap();
        safe.feed(FINISHING_EVENTS.as_bytes()).unwrap();
        safe.end().unwrap();
        assert_eq!(safe.sink.text, "<c>whole response");
        assert_eq!(safe.content, "whole response");
        assert!(safe.complete());
    }
}
