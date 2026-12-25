//! One chat turn over HTTP: the request body, the streamed reply printed as it
//! arrives, and how the turn ended.
//!
//! Port of `zig/src/server/chat_cli_turn.zig` (437 lines). HTTPS is not spoken
//! (the server crate carries no TLS client); plain-HTTP servers are supported.

use crate::benchmark_sse;
use crate::benchmark_stream::{self, OpenError, ReadError, ResponseReader};
use crate::chat_cli_history::History;
use crate::chat_cli_reply::{Failure as ReplyFailure, Kind, Reply, Sink};
use serde_json::{Map, Value};
use std::io::Write;

/// Upstream: `chat_cli_turn.zig:11  pub const user_agent`.
pub const USER_AGENT: &str = "TensorFold-chat/1";

/// What every request of a chat sends besides its messages.
///
/// Upstream: `chat_cli_turn.zig:16  pub const Settings`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    pub model: String,
    pub temperature: Option<f64>,
    pub max_tokens: Option<i64>,
    pub no_thinking: bool,
}

/// How a reply is shown: reasoning dimmed or hidden, and on a terminal its styles and only printable text.
///
/// Upstream: `chat_cli_turn.zig:19  pub const Show`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Show {
    pub thinking: bool,
    pub terminal: bool,
}

/// Every configured secret in its decoded and raw-header forms, shared by all response boundaries.
///
/// Upstream: `chat_cli_turn.zig:22  pub const Credentials`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Credentials {
    pub forms: Vec<String>,
}

impl Credentials {
    /// Upstream: `chat_cli_turn.zig:24  pub fn init`.
    pub fn init(secrets: &[&str]) -> Credentials {
        let mut forms: Vec<String> = Vec::new();
        for secret in secrets {
            if secret.is_empty() {
                continue;
            }
            forms.push((*secret).to_string());
            if let Some(raw) = benchmark_stream::raw_header(secret) {
                let body = &raw[7..];
                if body != secret.as_bytes() {
                    if let Ok(s) = std::str::from_utf8(body) {
                        if s != *secret {
                            forms.push(s.to_string());
                        }
                    }
                }
            }
        }
        Credentials { forms }
    }

    fn refs(&self) -> Vec<&str> {
        self.forms.iter().map(String::as_str).collect()
    }

    /// Sanitize and redact without truncating; null means consume and suppress.
    ///
    /// Upstream: `chat_cli_turn.zig:40  pub fn safe`.
    pub fn safe(&self, text: &str) -> Option<String> {
        benchmark_sse::redact_contained(text, &self.refs())
    }

    /// Sanitize before matching, redact before limiting, and contain the final candidate.
    ///
    /// Upstream: `chat_cli_turn.zig:45  pub fn clean`.
    pub fn clean(&self, text: &str, limit: usize) -> Option<String> {
        benchmark_sse::clean_contained(text, &self.refs(), limit)
    }

    /// Containment-only validation for a composed or already-safe candidate.
    ///
    /// Upstream: `chat_cli_turn.zig:50  pub fn check`.
    pub fn check(&self, text: &str) -> String {
        benchmark_sse::suppress(text, &self.refs())
    }
}

/// A finished reply: its answer, whether it stopped at its token limit, and whether reasoning came.
///
/// Upstream: `chat_cli_turn.zig:53  pub const Finished`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finished {
    pub content: String,
    pub cut: bool,
    pub reasoned: bool,
}

/// Refused, failed or never sent: why, whether the server could not be reached, and a refusal's HTTP status.
///
/// Upstream: `chat_cli_turn.zig:56  pub const Failure`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub reason: String,
    pub connect: bool,
    pub status: u16,
}

/// Upstream: `chat_cli_turn.zig:58  pub const Ended`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ended {
    Finished(Finished),
    /// A stop signal ended it; the answer printed so far.
    Stopped(String),
    Failed(Failure),
}

/// The streamed request: the model, the messages, then the settings the chat was given.
///
/// Upstream: `chat_cli_turn.zig:66  pub fn body`.
pub fn body(settings: &Settings, history: &History, user: &str) -> Vec<u8> {
    let mut o = Map::new();
    o.insert("model".into(), Value::String(settings.model.clone()));
    o.insert("messages".into(), Value::Array(history.messages(user)));
    o.insert("stream".into(), Value::Bool(true));
    if let Some(n) = settings.max_tokens {
        o.insert("max_tokens".into(), Value::from(n));
    }
    if let Some(t) = settings.temperature {
        o.insert(
            "temperature".into(),
            serde_json::Number::from_f64(t)
                .map(Value::Number)
                .unwrap_or(Value::Null),
        );
    }
    if settings.no_thinking {
        let mut kw = Map::new();
        kw.insert("enable_thinking".into(), Value::Bool(false));
        o.insert("chat_template_kwargs".into(), Value::Object(kw));
    }
    crate::json::stringify(&Value::Object(o), &crate::json_write::Options::default()).into_bytes()
}

fn contains_request(request: &[u8], forms: &[&str]) -> bool {
    if tensorfold_core::credential::contains(request, &forms.iter().map(|s| s.as_bytes()).collect::<Vec<_>>()) {
        return true;
    }
    let mut found = false;
    let result = crate::json_parse::scan_strings(request, &mut |text| {
        if !found
            && tensorfold_core::credential::contains(
                text.as_bytes(),
                &forms.iter().map(|s| s.as_bytes()).collect::<Vec<_>>(),
            )
        {
            found = true;
        }
        Ok(())
    });
    match result {
        Ok(_) => found,
        Err(_) => true, // A direct application/json body that cannot be parsed completely never leaves.
    }
}

/// The exact serialized request, or null when credential containment suppresses it; null must never be POSTed.
///
/// Upstream: `chat_cli_turn.zig:102  pub fn checkedBody`.
pub fn checked_body(
    settings: &Settings,
    history: &History,
    user: &str,
    credentials: &Credentials,
) -> Option<Vec<u8>> {
    let request = body(settings, history, user);
    if contains_request(&request, &credentials.refs()) {
        return None;
    }
    Some(request)
}

/// One streamed turn to ``url``, the chat route, printed to ``out`` as it arrives; a stop signal ends it ``stopped``.
///
/// Upstream: `chat_cli_turn.zig:109  pub fn run`.
pub fn run(
    url: &str,
    key: Option<&str>,
    credentials: &Credentials,
    request: &[u8],
    out: &mut dyn Write,
    show: Show,
    legacy_key: bool,
) -> Ended {
    run_internal(
        url,
        key,
        credentials,
        request,
        out,
        show,
        legacy_key,
        false,
        MANAGED_REFUSAL_TIMEOUT_S,
    )
}

/// Managed start reads a bounded-size refusal under a 30-second outer deadline; Ctrl-C still cancels it.
///
/// Upstream: `chat_cli_turn.zig:114  pub fn runManagedStart`.
pub fn run_managed_start(
    url: &str,
    key: Option<&str>,
    credentials: &Credentials,
    request: &[u8],
    out: &mut dyn Write,
    show: Show,
    legacy_key: bool,
) -> Ended {
    run_internal(
        url,
        key,
        credentials,
        request,
        out,
        show,
        legacy_key,
        true,
        MANAGED_REFUSAL_TIMEOUT_S,
    )
}

/// Managed start with an explicit refusal deadline so stalled-socket tests finish in milliseconds.
///
/// Upstream: `chat_cli_turn.zig:119  pub fn runManagedStartWithTimeout`.
#[allow(clippy::too_many_arguments)]
pub fn run_managed_start_with_timeout(
    url: &str,
    key: Option<&str>,
    credentials: &Credentials,
    request: &[u8],
    out: &mut dyn Write,
    show: Show,
    legacy_key: bool,
    timeout_s: f64,
) -> Ended {
    run_internal(
        url,
        key,
        credentials,
        request,
        out,
        show,
        legacy_key,
        true,
        timeout_s,
    )
}

/// Upstream: `chat_cli_turn.zig:123  pub const managed_refusal_timeout_s`.
pub const MANAGED_REFUSAL_TIMEOUT_S: f64 = 30.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failed {
    Lost,
    Stream,
    Output,
}

#[allow(clippy::too_many_arguments)]
fn run_internal(
    url: &str,
    key: Option<&str>,
    credentials: &Credentials,
    request: &[u8],
    out: &mut dyn Write,
    show: Show,
    legacy_key: bool,
    complete_refusal: bool,
    refusal_timeout_s: f64,
) -> Ended {
    let refs = credentials.refs();
    let url_contains = tensorfold_core::credential::contains(url.as_bytes(), &refs.iter().map(|s| s.as_bytes()).collect::<Vec<_>>());
    if url_contains || contains_request(request, &refs) {
        return Ended::Failed(Failure {
            reason: tensorfold_core::credential::WITHHELD.to_string(),
            connect: false,
            status: 0,
        });
    }
    let bearer = match key {
        Some(k) => {
            let header = if legacy_key {
                benchmark_stream::legacy_header(k)
            } else {
                benchmark_stream::raw_header(k)
            };
            match header {
                Some(h) => Some(h),
                None => {
                    return Ended::Failed(Failure {
                        reason: "API key cannot be encoded as a bounded header".into(),
                        connect: false,
                        status: 0,
                    })
                }
            }
        }
        None => None,
    };
    let start = benchmark_stream::now();
    let outer_deadline = if complete_refusal {
        start + benchmark_stream::nanoseconds(refusal_timeout_s)
    } else {
        start + benchmark_stream::nanoseconds(1e7)
    };
    let mut headers = vec![
        ("Content-Type".to_string(), "application/json".to_string()),
        ("Accept-Encoding".to_string(), "identity".to_string()),
        ("User-Agent".to_string(), USER_AGENT.to_string()),
        ("Accept".to_string(), "text/event-stream".to_string()),
    ];
    if let Some(h) = bearer {
        let as_chars: String = h.into_iter().map(|b| b as char).collect();
        headers.push(("Authorization".to_string(), as_chars));
    }
    let resp = match benchmark_stream::open_http(
        "POST",
        url,
        &headers,
        Some(request),
        outer_deadline,
    ) {
        Ok(r) => r,
        Err(OpenError::Stopped) => return Ended::Stopped(String::new()),
        Err(OpenError::Timeout) => {
            return Ended::Failed(Failure {
                reason: "the managed first reply timed out after 30 seconds".into(),
                connect: false,
                status: 0,
            })
        }
        Err(OpenError::Connection) => {
            return Ended::Failed(Failure {
                reason: format!("could not reach the server at {url}"),
                connect: true,
                status: 0,
            })
        }
    };
    let status = resp.status;
    let content_type = resp.content_type.clone();
    let mut resp = resp;
    if !(200..300).contains(&status) {
        let (bytes, timeout) = if complete_refusal {
            let body = benchmark_stream::read_refusal_body(&mut resp, outer_deadline, true);
            if benchmark_stream::stop_requested() && body.timeout {
                return Ended::Stopped(String::new());
            }
            (body.bytes, body.timeout)
        } else {
            let deadline =
                (benchmark_stream::now() + benchmark_stream::nanoseconds(0.1)).min(outer_deadline);
            let body = benchmark_stream::read_refusal_body(&mut resp, deadline, false);
            if benchmark_stream::stop_requested() {
                return Ended::Stopped(String::new());
            }
            (if body.complete { body.bytes } else { Vec::new() }, false)
        };
        let mut reason = benchmark_sse::refusal_redacted(status, &bytes, &refs);
        if timeout {
            reason.push_str("; refusal body timed out after 30 seconds");
        }
        return Ended::Failed(Failure {
            reason: credentials.check(&reason),
            connect: false,
            status,
        });
    }
    if !benchmark_stream::event_stream(content_type.as_deref()) {
        let ct = content_type.filter(|s| !s.is_empty()).unwrap_or_else(|| "none".into());
        let text = credentials
            .clean(&ct, benchmark_sse::LINE_LIMIT)
            .unwrap_or_else(|| tensorfold_core::credential::WITHHELD.to_string());
        let reason = if text.is_empty() {
            "the server did not answer with an event stream".to_string()
        } else {
            format!("the server answered with {text}, not an event stream")
        };
        return Ended::Failed(Failure {
            reason: credentials.check(&reason),
            connect: false,
            status: 0,
        });
    }
    let mut reader = ResponseReader::new(resp, outer_deadline, true);
    let printer = Printer {
        out,
        show,
        thinking: false,
        hinted: false,
        answered: false,
        open_line: false,
    };
    let mut reply = Reply::with_secrets(printer, credentials.forms.clone());
    let mut failed: Option<Failed> = None;
    let mut stopped = false;
    loop {
        if reply.done {
            break;
        }
        match reader.read_chunk() {
            Ok(Some(chunk)) => match reply.feed(&chunk) {
                Ok(()) => {}
                Err(ReplyFailure::WriteFailed) => {
                    failed = Some(Failed::Output);
                    break;
                }
                Err(_) => {
                    failed = Some(Failed::Stream);
                    break;
                }
            },
            Ok(None) => break,
            Err(ReadError::Stopped) => {
                stopped = true;
                break;
            }
            Err(ReadError::Timeout) => {
                if complete_refusal {
                    let _ = reply.end();
                    reply.sink.end();
                    return Ended::Failed(Failure {
                        reason: "the managed first reply timed out after 30 seconds".into(),
                        connect: false,
                        status: 0,
                    });
                }
                failed = Some(Failed::Lost);
                break;
            }
            Err(ReadError::TooLarge) => {
                failed = Some(Failed::Stream);
                break;
            }
            Err(ReadError::Truncated | ReadError::Connection) => {
                failed = Some(Failed::Lost);
                break;
            }
        }
    }
    if stopped || benchmark_stream::stop_requested() && failed.is_none() {
        let content = reply.content.clone();
        let _ = reply.end();
        reply.sink.end();
        return Ended::Stopped(content);
    }
    let _ = reply.end();
    reply.sink.end();
    if let Some(f) = failed {
        let reason = match f {
            Failed::Lost => "the connection to the server broke during the reply",
            Failed::Stream => "the server sent a malformed event stream",
            Failed::Output => "could not write the reply",
        };
        return Ended::Failed(Failure {
            reason: credentials.check(reason),
            connect: false,
            status: 0,
        });
    }
    if let Some(why) = reply.failure.clone() {
        return Ended::Failed(Failure {
            reason: why,
            connect: false,
            status: 0,
        });
    }
    if !reply.complete() {
        return Ended::Failed(Failure {
            reason: "the server closed the stream before the reply finished".into(),
            connect: false,
            status: 0,
        });
    }
    Ended::Finished(Finished {
        content: reply.content.clone(),
        cut: reply.finish.as_deref() == Some("length"),
        reasoned: reply.reasoned,
    })
}

const DIM: &str = "\x1b[2m";
const PLAIN: &str = "\x1b[0m";
const CLEAR_LINE: &str = "\r\x1b[K";

/// Pieces to ``out`` as they arrive, flushed at once, styled as ``show`` asks.
struct Printer<'a> {
    out: &'a mut dyn Write,
    show: Show,
    /// Shown reasoning is open: dimmed on a terminal, and a blank line comes before the answer.
    thinking: bool,
    /// The "thinking..." hint for hidden reasoning is on the line.
    hinted: bool,
    answered: bool,
    /// The last byte written was not a newline.
    open_line: bool,
}

impl Sink for Printer<'_> {
    fn piece(&mut self, kind: Kind, text: &str) -> Result<(), ReplyFailure> {
        self.write(kind, text)
            .map_err(|_| ReplyFailure::WriteFailed)?;
        self.out.flush().map_err(|_| ReplyFailure::WriteFailed)
    }
}

impl Printer<'_> {
    fn write(&mut self, kind: Kind, text: &str) -> std::io::Result<()> {
        if kind == Kind::Reasoning && !self.show.thinking {
            if !self.show.terminal || self.hinted || self.answered {
                return Ok(());
            }
            self.out
                .write_all(format!("{DIM}thinking...{PLAIN}").as_bytes())?;
            self.hinted = true;
            return Ok(());
        }
        if self.hinted {
            self.out.write_all(CLEAR_LINE.as_bytes())?;
        }
        self.hinted = false;
        if kind == Kind::Reasoning && !self.thinking {
            if self.show.terminal {
                self.out.write_all(DIM.as_bytes())?;
            }
            self.thinking = true;
        }
        if kind == Kind::Content && self.thinking {
            if self.show.terminal {
                self.out.write_all(PLAIN.as_bytes())?;
            }
            self.out
                .write_all(if self.open_line { b"\n\n" } else { b"\n" })?;
            self.thinking = false;
            self.open_line = false;
        }
        if kind == Kind::Content {
            self.answered = true;
        }
        if text.is_empty() {
            return Ok(());
        }
        if self.show.terminal {
            printable(self.out, text)?;
        } else {
            self.out.write_all(text.as_bytes())?;
        }
        self.open_line = !text.ends_with('\n');
        Ok(())
    }

    /// After the reply: the hint gone, styles off and the cursor at the start of a line.
    fn end(&mut self) {
        if self.hinted {
            let _ = self.out.write_all(CLEAR_LINE.as_bytes());
        }
        if self.thinking && self.show.terminal {
            let _ = self.out.write_all(PLAIN.as_bytes());
        }
        if self.open_line {
            let _ = self.out.write_all(b"\n");
        }
        let _ = self.out.flush();
    }
}

/// ``text`` without control characters besides newline and tab, so a reply cannot move the cursor or restyle.
///
/// Upstream: `chat_cli_turn.zig:321  fn printable`.
fn printable(out: &mut dyn Write, text: &str) -> std::io::Result<()> {
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i];
        let c1 = c == 0xc2
            && i + 1 < bytes.len()
            && bytes[i + 1] >= 0x80
            && bytes[i + 1] < 0xa0;
        let drop: usize = if c1 {
            2
        } else if (c < 0x20 && c != b'\n' && c != b'\t') || c == 0x7f {
            1
        } else {
            0
        };
        if drop == 0 {
            i += 1;
            continue;
        }
        out.write_all(&bytes[start..i])?;
        i += drop;
        start = i;
    }
    out.write_all(&bytes[start..])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history_with(system: Option<&str>, turns: &[(&str, &str)]) -> History {
        let mut h = History::new();
        if let Some(s) = system {
            h.set_system(s);
        }
        for (u, a) in turns {
            h.keep(u, a);
        }
        h
    }

    /// Upstream: `chat_cli_turn.zig:339  test "chat CLI: the request body
    /// sends the history, stream and only the settings given"`.
    #[test]
    fn chat_cli_the_request_body_sends_the_history_stream_and_only_the_settings_given() {
        let h = history_with(Some("Be brief."), &[("one", "1")]);
        let got = body(
            &Settings {
                model: "m".into(),
                ..Settings::default()
            },
            &h,
            "two",
        );
        assert_eq!(
            String::from_utf8(got).unwrap(),
            "{\"model\": \"m\", \"messages\": [{\"role\": \"system\", \"content\": \"Be brief.\"}, {\"role\": \"user\", \"content\": \"one\"}, {\"role\": \"assistant\", \"content\": \"1\"}, {\"role\": \"user\", \"content\": \"two\"}], \"stream\": true}"
        );
        let mut h2 = history_with(Some("Be brief."), &[]);
        h2.clear();
        let got = body(
            &Settings {
                model: "m".into(),
                temperature: Some(0.0),
                max_tokens: Some(64),
                no_thinking: true,
            },
            &h2,
            "q",
        );
        assert_eq!(
            String::from_utf8(got).unwrap(),
            "{\"model\": \"m\", \"messages\": [{\"role\": \"system\", \"content\": \"Be brief.\"}, {\"role\": \"user\", \"content\": \"q\"}], \"stream\": true, \"max_tokens\": 64, \"temperature\": 0.0, \"chat_template_kwargs\": {\"enable_thinking\": false}}"
        );
    }

    /// Upstream: `chat_cli_turn.zig:353  test "chat CLI: final request
    /// containment catches JSON escape synthesis in model IDs and retained replies"`.
    #[test]
    fn chat_cli_final_request_containment_catches_json_escape_synthesis_in_model_ids_and_retained_replies() {
        for (secret, decoded, escaped) in [
            ("\\u00e9", "\u{e9}", "\\u00e9"),
            ("\\n", "\n", "\\n"),
            ("\\\"", "\"", "\\\""),
            ("\\\\", "\\", "\\\\"),
            ("\u{e9}abc", "\u{e9}abc", "\\u00e9abc"),
        ] {
            let credentials = Credentials {
                forms: vec![secret.to_string()],
            };
            let mut retained = history_with(None, &[]);
            retained.keep("question", decoded);
            if secret != decoded {
                assert!(!decoded.contains(secret));
            }
            let from_history = body(
                &Settings {
                    model: "m".into(),
                    ..Settings::default()
                },
                &retained,
                "next",
            );
            assert!(String::from_utf8_lossy(&from_history).contains(escaped));
            assert!(checked_body(
                &Settings {
                    model: "m".into(),
                    ..Settings::default()
                },
                &retained,
                "next",
                &credentials
            )
            .is_none());

            let empty = history_with(None, &[]);
            let from_model = body(
                &Settings {
                    model: decoded.into(),
                    ..Settings::default()
                },
                &empty,
                "next",
            );
            assert!(String::from_utf8_lossy(&from_model).contains(escaped));
            assert!(checked_body(
                &Settings {
                    model: decoded.into(),
                    ..Settings::default()
                },
                &empty,
                "next",
                &credentials
            )
            .is_none());
        }
    }

    /// Upstream: `chat_cli_turn.zig:381  test "chat CLI: final request
    /// containment catches a key completed by a retained backslash and structural quote"`.
    #[test]
    fn chat_cli_final_request_containment_catches_a_key_completed_by_a_retained_backslash_and_structural_quote() {
        let credentials = Credentials {
            forms: vec!["\\\"".into()],
        };
        let mut h = history_with(None, &[]);
        h.keep("question", "safe decoded reply ending in \\");
        assert!(!h.turns[0].assistant.contains("\\\""));
        assert!(checked_body(
            &Settings {
                model: "m".into(),
                ..Settings::default()
            },
            &h,
            "next",
            &credentials
        )
        .is_none());
        let request = body(
            &Settings {
                model: "m".into(),
                ..Settings::default()
            },
            &h,
            "next",
        );
        assert!(String::from_utf8_lossy(&request).contains("\\\\\""));
        assert!(String::from_utf8_lossy(&request).contains("\\\""));
        assert!(checked_body(
            &Settings {
                model: "m".into(),
                ..Settings::default()
            },
            &h,
            "again",
            &credentials
        )
        .is_none());
        assert_eq!(h.turns.len(), 1);
    }

    /// Upstream: `chat_cli_turn.zig:399  test "chat CLI: final request
    /// containment preserves an ordinary serialized body byte for byte"`.
    #[test]
    fn chat_cli_final_request_containment_preserves_an_ordinary_serialized_body_byte_for_byte() {
        let credentials = Credentials {
            forms: vec![
                "\\u00e9".into(),
                "\\n".into(),
                "\\\"".into(),
                "\\\\".into(),
                "abcdefghi".into(),
            ],
        };
        let h = history_with(None, &[("one", "1")]);
        let settings = Settings {
            model: "m".into(),
            ..Settings::default()
        };
        let expected = body(&settings, &h, "abc% safe");
        let checked = checked_body(&settings, &h, "abc% safe", &credentials).expect("safe body");
        assert_eq!(checked, expected);
    }

    /// Upstream: `chat_cli_turn.zig:411  test "chat CLI: on a terminal hidden
    /// reasoning shows a hint, shown reasoning is dimmed, and control
    /// characters are dropped"`.
    #[test]
    fn chat_cli_on_a_terminal_hidden_reasoning_shows_a_hint_shown_reasoning_is_dimmed_and_control_characters_are_dropped() {
        let cases = [
            (
                Show::default(),
                "Hi \x1b[31mthere\x07\r\u{9b}\n",
            ),
            (
                Show {
                    terminal: true,
                    thinking: false,
                },
                "\x1b[2mthinking...\x1b[0m\r\x1b[KHi [31mthere\n",
            ),
            (
                Show {
                    terminal: false,
                    thinking: true,
                },
                "Let me see.\n\nHi \x1b[31mthere\x07\r\u{9b}\n",
            ),
            (
                Show {
                    terminal: true,
                    thinking: true,
                },
                "\x1b[2mLet me see.\x1b[0m\n\nHi [31mthere\n",
            ),
        ];
        for (show, want) in cases {
            let mut out: Vec<u8> = Vec::new();
            {
                let mut p = Printer {
                    out: &mut out,
                    show,
                    thinking: false,
                    hinted: false,
                    answered: false,
                    open_line: false,
                };
                p.piece(Kind::Reasoning, "Let me ").unwrap();
                p.piece(Kind::Reasoning, "see.").unwrap();
                p.piece(Kind::Content, "Hi \x1b[31mthere\x07\r\u{9b}")
                    .unwrap();
                if !show.thinking {
                    p.piece(Kind::Reasoning, "reasoning after the answer is never hinted")
                        .unwrap();
                }
                p.end();
            }
            assert_eq!(String::from_utf8_lossy(&out), want);
        }
        let mut out: Vec<u8> = Vec::new();
        {
            let mut stopped = Printer {
                out: &mut out,
                show: Show {
                    thinking: true,
                    terminal: true,
                },
                thinking: false,
                hinted: false,
                answered: false,
                open_line: false,
            };
            stopped.piece(Kind::Reasoning, "cut off").unwrap();
            stopped.end();
        }
        assert_eq!(
            String::from_utf8_lossy(&out),
            "\x1b[2mcut off\x1b[0m\n"
        );
    }

    /// Upstream: `benchmark_stream_test.zig:508  test "chat CLI: managed
    /// first reply bounds empty and partial refusal bodies and redacts
    /// partial text"` (the turn half).
    #[test]
    fn chat_cli_managed_first_reply_bounds_empty_and_partial_refusal_bodies_and_redacts_partial_text() {
        use crate::benchmark_fake::{Fake, Route, Write};
        let secret = "fixture-stall-secret";
        let forms: Vec<String> = vec![secret.to_string()];
        let credentials = Credentials { forms };
        for partial in ["", "partial upstream failure fixture-stall-secret"] {
            let head = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                partial.len() + 20
            );
            let mut bytes = head.into_bytes();
            bytes.extend_from_slice(partial.as_bytes());
            let gate = crate::benchmark_fake::Gate::new();
            let f = Fake::start(vec![Route::new(
                "POST",
                "/v1/chat/completions",
                vec![vec![Write::gated(bytes, gate.clone())]],
            )]);
            let mut out: Vec<u8> = Vec::new();
            let url = f.url("/v1/chat/completions");
            let started = benchmark_stream::now();
            let ended = run_managed_start_with_timeout(
                &url,
                None,
                &credentials,
                b"{}",
                &mut out,
                Show::default(),
                false,
                0.15,
            );
            let took = benchmark_stream::now() - started;
            assert_eq!(MANAGED_REFUSAL_TIMEOUT_S, 30.0);
            assert!(
                (150 * 1_000_000..5 * 1_000_000_000).contains(&took),
                "{took}"
            );
            match ended {
                Ended::Failed(f) => {
                    assert_eq!(f.status, 500);
                    assert!(f.reason.contains("HTTP 500"), "{}", f.reason);
                    assert!(
                        f.reason.contains("refusal body timed out after 30 seconds"),
                        "{}",
                        f.reason
                    );
                    if !partial.is_empty() {
                        assert!(f.reason.contains("partial upstream failure"));
                        assert!(f.reason.contains("[redacted]"));
                    }
                    assert!(!f.reason.contains(secret));
                }
                other => panic!("expected failed, got {other:?}"),
            }
            gate.release();
            f.stop();
        }
    }

    /// Upstream: `benchmark_stream_test.zig:469  test "chat CLI: a streamed
    /// reply authenticates Latin-1 bearer bytes and preserves unsupported
    /// legacy keys"` — the streaming half (the unicode containment guard is
    /// covered by the checkedBody walks).
    #[test]
    fn chat_cli_a_streamed_reply_authenticates_latin1_bearer_bytes_and_preserves_unsupported_legacy_keys() {
        use crate::benchmark_fake::{event, head_of, Fake, Route, Write};
        let token = "fixture-caf\u{e9}";
        let key_file = crate::benchmark_receipt::test_support::tmp_dir("turn-key").join("caller-key");
        std::fs::write(&key_file, token).unwrap();
        let mut bytes = head_of("200 OK", "text/event-stream");
        bytes.extend_from_slice(
            event("{\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Ready.\"},\"finish_reason\":\"stop\"}]}").as_bytes(),
        );
        bytes.extend_from_slice(event("[DONE]").as_bytes());
        let f = Fake::start_keyed(
            vec![Route::new(
                "POST",
                "/v1/chat/completions",
                vec![vec![Write::new(bytes)]],
            )],
            Some(&key_file),
        );
        let h = History::new();
        let body = body(
            &Settings {
                model: "m".into(),
                ..Settings::default()
            },
            &h,
            "ready?",
        );
        let mut out: Vec<u8> = Vec::new();
        let ended = run(
            &f.url("/v1/chat/completions"),
            Some(token),
            &Credentials::default(),
            &body,
            &mut out,
            Show::default(),
            false,
        );
        match ended {
            Ended::Finished(got) => assert_eq!(got.content, "Ready."),
            other => panic!("expected finished, got {other:?}"),
        }
        assert_eq!(
            f.header(0, "authorization").as_deref(),
            Some(b"Bearer fixture-caf\xe9".as_slice())
        );
        f.stop();
        let _ = std::fs::remove_dir_all(key_file.parent().unwrap());
    }
}
