//! serve --check-request FILE: whether a request body would be refused, in the
//! words a live request gets, unsent.
//!
//! Port of the host-reporting slice of `zig/src/server/request_check.zig`
//! (98 lines): the `Verdict` union (lines 11-17) and `write` (lines 86-98). The
//! live `check`/`run` probes need the full `openai.plan` + `chat.prepare`
//! pipeline and stay unported; they are filled in by the caller through
//! [`Verdict`] here.

use serde_json::Value;

/// A request the dry run does not fully check.
pub const UNCHECKED_PROMPT_LIST: &str =
    "a list of prompts: each is rendered and checked only when served";
/// --cortheon rewrites chat requests before the checks.
pub const UNCHECKED_CORTHEON: &str =
    "--cortheon: its program rewrites the request before the checks";

/// The verdict on `raw` as POST /v1/chat/completions (`is_chat`) or
/// /v1/completions gives it.
///
/// Upstream: `Verdict` (request_check.zig:11).
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    Admitted {
        prompt_tokens: usize,
        max_tokens: u32,
        may_compact: bool,
    },
    /// The status and body a live request gets; a stream sends a context
    /// refusal as its error event after a 200.
    Refused {
        status: u16,
        body: Value,
        streamed: bool,
    },
    /// Over the window under --compact-at: the server would compact the
    /// conversation, which generates.
    Compacts,
    /// A part of the run this dry run does not take, named.
    Unchecked(String),
}

/// The route line's spelling for the request kind.
fn route(is_chat: bool) -> &'static str {
    if is_chat {
        "/v1/chat/completions"
    } else {
        "/v1/completions"
    }
}

/// The dry run's report: its first line the verdict, a refusal's body after it
/// exactly as the server sends it.
///
/// Upstream: `write` (request_check.zig:87). The Zig writer becomes an owned
/// `String`; the body uses serde_json's compact text (non-ASCII kept, as
/// `json.stringify(.{ .ascii = false })` does).
#[must_use]
pub fn write(path: &str, is_chat: bool, verdict: &Verdict) -> String {
    let route = route(is_chat);
    match verdict {
        Verdict::Admitted {
            prompt_tokens,
            max_tokens,
            may_compact,
        } => format!(
            "{path} as {route}: admitted ({prompt_tokens} prompt tokens, a reply of at most {max_tokens}{}); nothing generated\n",
            if *may_compact {
                "; --compact-at may compact it first"
            } else {
                ""
            }
        ),
        Verdict::Refused {
            status,
            body,
            streamed,
        } => {
            let mut out = if *streamed {
                format!("{path} as {route}: refused, as a stream's error event\n")
            } else {
                format!("{path} as {route}: refused, HTTP {status}\n")
            };
            let encoded = serde_json::to_string(body).unwrap_or_else(|_| "null".to_string());
            out.push_str(&encoded);
            out.push('\n');
            out
        }
        Verdict::Compacts => format!(
            "{path} as {route}: over the context window; --compact-at would compact it (not run here)\n"
        ),
        Verdict::Unchecked(why) => {
            format!("{path} as {route}: not checked: {why}\n")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Mirrors `request_limits_test.zig:155-162`: the verdict line, then the
    /// body as the server sends it, for the five-image refusal.
    #[test]
    fn refused_report_is_the_status_line_then_the_live_body() {
        let body = json!({
            "error": {
                "message": "a request may hold at most 4 images (--vision-max-images); it has 5",
                "type": "invalid_request_error",
                "param": null,
                "code": null
            }
        });
        let got_body = serde_json::to_string(&body).unwrap();
        let verdict = Verdict::Refused {
            status: 400,
            body,
            streamed: false,
        };
        let want = format!("five.json as /v1/chat/completions: refused, HTTP 400\n{got_body}\n");
        assert_eq!(write("five.json", true, &verdict), want);
    }

    /// Port-added: the streamed refusal line omits HTTP and keeps the body
    /// after it (`request_check.zig:91-93`).
    #[test]
    fn a_streamed_refusal_names_the_error_event() {
        let verdict = Verdict::Refused {
            status: 200,
            body: json!({"error": {"message": "context_length_exceeded"}}),
            streamed: true,
        };
        assert_eq!(
            write("long.json", true, &verdict),
            "long.json as /v1/chat/completions: refused, as a stream's error event\n{\"error\":{\"message\":\"context_length_exceeded\"}}\n"
        );
    }

    /// Port-added: admitted with and without compact-at, on both routes.
    #[test]
    fn admitted_reports_tokens_limit_and_compaction() {
        let verdict = Verdict::Admitted {
            prompt_tokens: 12,
            max_tokens: 64,
            may_compact: false,
        };
        assert_eq!(
            write("a.json", true, &verdict),
            "a.json as /v1/chat/completions: admitted (12 prompt tokens, a reply of at most 64); nothing generated\n"
        );
        let compacts = Verdict::Admitted {
            prompt_tokens: 12,
            max_tokens: 64,
            may_compact: true,
        };
        assert_eq!(
            write("a.json", false, &compacts),
            "a.json as /v1/completions: admitted (12 prompt tokens, a reply of at most 64; --compact-at may compact it first); nothing generated\n"
        );
    }

    /// Port-added: compacts and both unchecked reasons, plus non-ASCII body
    /// text surviving the compact JSON encode.
    #[test]
    fn compacts_and_unchecked_reports_name_their_reason() {
        assert_eq!(
            write("wide.json", true, &Verdict::Compacts),
            "wide.json as /v1/chat/completions: over the context window; --compact-at would compact it (not run here)\n"
        );
        assert_eq!(
            write(
                "list.json",
                false,
                &Verdict::Unchecked(UNCHECKED_PROMPT_LIST.to_string())
            ),
            "list.json as /v1/completions: not checked: a list of prompts: each is rendered and checked only when served\n"
        );
        assert_eq!(
            write(
                "c.json",
                true,
                &Verdict::Unchecked(UNCHECKED_CORTHEON.to_string())
            ),
            "c.json as /v1/chat/completions: not checked: --cortheon: its program rewrites the request before the checks\n"
        );
        let verdict = Verdict::Refused {
            status: 400,
            body: json!({"error": {"message": "bad é"}}),
            streamed: false,
        };
        assert_eq!(
            write("u.json", true, &verdict),
            "u.json as /v1/chat/completions: refused, HTTP 400\n{\"error\":{\"message\":\"bad é\"}}\n"
        );
    }
}
