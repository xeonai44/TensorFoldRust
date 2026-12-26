//! A text prompt in ERNIE 5.5's chat encoding, with the spans that came from
//! the request, and its ids and text.
//!
//! Port of the render half of `zig/src/families/ernie5_5/prompt.zig` (71 lines)
//! and its host test `template_test.zig` (44 lines). The tokenizer bridge
//! (`encode`/`decode` using `tokenizer.encodeMasked`) is not ported: the core
//! tokenizer port has no span-masked encoder yet.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Low,
    Medium,
    High,
}

impl Effort {
    fn as_str(self) -> &'static str {
        match self {
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
        }
    }
}

/// One user turn, an optional system turn before it, and whether and how hard
/// the model thinks.
///
/// Upstream: `prompt.zig:8  pub const Request`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request<'a> {
    pub user: &'a str,
    pub system: Option<&'a str>,
    pub thinking: bool,
    /// The encoding writes it only when thinking; `high` is its default.
    pub effort: Effort,
}

/// A byte span `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

/// The rendered text and the byte spans of request text in it, which no
/// added token may begin, end or cross.
///
/// Upstream: `prompt.zig:22  pub const Rendered`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rendered {
    pub text: String,
    pub spans: Vec<Span>,
}

const MASK: &str = "<|ERNIE_MASK|>";
const START: &str = "<|ernie:im_start|>";
const END: &str = "<|ernie:im_end|>";
const THINK: &str = "<ernie:think>";
const THINK_END: &str = "</ernie:think>";

struct Builder {
    text: String,
    spans: Vec<Span>,
}

impl Builder {
    fn protocol(&mut self, s: &str) {
        self.text.push_str(s);
    }

    fn request(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        let at = self.text.len();
        self.text.push_str(s);
        self.spans.push(Span {
            start: at,
            end: at + s.len(),
        });
    }
}

/// The prompt for `req` up to the assistant's opening, which holds an open
/// think tag or an empty think pair.
///
/// Upstream: `prompt.zig:43  pub fn render`.
#[must_use]
pub fn render(req: &Request<'_>) -> Rendered {
    let mut b = Builder {
        text: String::new(),
        spans: Vec::new(),
    };
    b.protocol(MASK);
    b.protocol(START);
    b.protocol("system\n");
    if let Some(s) = req.system {
        b.protocol("<ernie:system_setting>\n");
        b.request(s);
        b.protocol("\n</ernie:system_setting>\n");
    }
    b.protocol("<ernie:global_setting>");
    if req.thinking {
        b.protocol("\nreasoning_effort=");
        b.request(req.effort.as_str());
    }
    b.protocol("\n</ernie:global_setting>");
    b.protocol(END);
    b.protocol("\n");
    b.protocol(START);
    b.protocol("user\n");
    b.request(req.user);
    b.protocol(END);
    b.protocol("\n");
    b.protocol(START);
    b.protocol("assistant\n");
    if req.thinking {
        b.protocol(THINK);
    } else {
        b.protocol(THINK);
        b.protocol(THINK_END);
    }
    Rendered {
        text: b.text,
        spans: b.spans,
    }
}

/// Upstream's default request values for callers building one from parts.
impl Default for Request<'_> {
    fn default() -> Self {
        Request {
            user: "",
            system: None,
            thinking: true,
            effort: Effort::High,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const PROMPT_CASES: &str = include_str!("../fixtures/prompt_cases.json");
    const MINI_CASES: &str = include_str!("../fixtures/mini_cases.json");

    fn check(json: &str) {
        let doc: Value = serde_json::from_str(json).expect("fixture json");
        let chat = doc["chat"].as_array().expect("chat");
        let raw = doc["raw"].as_array().expect("raw");
        assert!(!chat.is_empty() && !raw.is_empty());
        for c in chat {
            let effort = match c.get("effort").and_then(Value::as_str) {
                Some("low") => Effort::Low,
                Some("medium") => Effort::Medium,
                Some("high") | None => Effort::High,
                Some(other) => panic!("BadFixture effort {other}"),
            };
            let req = Request {
                user: c["user"].as_str().expect("user"),
                system: c.get("system").and_then(Value::as_str),
                thinking: c
                    .get("thinking")
                    .is_none_or(|v| v.as_bool().expect("thinking")),
                effort,
            };
            let r = render(&req);
            assert_eq!(r.text, c["text"].as_str().expect("text"));
            let spans = c["spans"].as_array().expect("spans");
            assert_eq!(spans.len(), r.spans.len());
            for (want, got) in spans.iter().zip(r.spans.iter()) {
                let pair = want.as_array().expect("span pair");
                assert_eq!(
                    Span {
                        start: pair[0].as_u64().expect("start") as usize,
                        end: pair[1].as_u64().expect("end") as usize,
                    },
                    *got
                );
            }
        }
    }

    #[test]
    fn each_request_renders_to_the_release_encodings_text_with_its_request_spans() {
        // Mirrors template_test.zig:37.
        check(PROMPT_CASES);
        check(MINI_CASES);
    }
}
