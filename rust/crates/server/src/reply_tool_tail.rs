//! The first byte of a suffix made only of whole call envelopes and
//! whitespace.
//!
//! Port of `zig/src/server/reply_tool_tail.zig` (36 lines). `reply_text.zig`'s
//! closed-thinking split asks this module whether a reply whose answer is empty
//! is really a tail call written before the close marker, so it can lift that
//! whole trailing call out of reasoning (`reply_text.zig:193`). The existing
//! `reply_text.rs` / `logprob_parts.rs` split still leaves the call in
//! reasoning (their documented `no reply_tool_tail port` note); this module is
//! the bounded host surface, unwired until those callers take it.

use crate::reply_code::{Scanner, Status};
use crate::reply_text::{find_tag, py_strip, CALLS};

/// The call openers a stream watches for, with their payload leads.
///
/// Upstream: `reply.Openers` (reply_text.zig:35). Rust's `reply_text` keeps
/// the openers and leads private; this module carries the same shape so the
/// host walk needs no production edit to `reply_text.rs`.
#[derive(Clone, Copy, Debug)]
pub struct Openers<'a> {
    pub calls: &'a [(&'a str, &'a str)],
    pub leads: &'a [&'a [&'a str]],
}

/// Each opener's payload lead, in `reply_text.zig:12` order (`CALLS`): only
/// Gemma 4's `call:`/`:`, the DSML invokes and LFM2's none; the others expect
/// the payload directly. Upstream: `leads` (reply_text.zig:31).
const SHARED_LEADS: [&[&str]; 6] = [
    &[],
    &["call:", ":"],
    &["<\u{ff5c}DSML\u{ff5c}invoke"],
    &[],
    &["<\u{ff5c}DSML\u{ff5c} invoke"],
    &["<\u{ff5c}DSML\u{ff5c}invoke"],
];

/// MiniMax-M3's close marker: its own call block is watched only there.
/// Upstream: `mm_markers.close` (reply_text.zig:8) and `mm_calls` (:38).
pub const MM_CLOSE: &str = "</mm:think>";

const MM_CALLS: [(&str, &str); 7] = [
    CALLS[0],
    CALLS[1],
    CALLS[2],
    CALLS[3],
    CALLS[4],
    CALLS[5],
    (
        "]<]minimax[>[<tool_call>",
        "]<]minimax[>[</tool_call>",
    ),
];

const MM_LEADS: [&[&str]; 7] = [
    &[],
    &["call:", ":"],
    &["<\u{ff5c}DSML\u{ff5c}invoke"],
    &[],
    &["<\u{ff5c}DSML\u{ff5c} invoke"],
    &["<\u{ff5c}DSML\u{ff5c}invoke"],
    &[],
];

/// Upstream: `reply.shared_openers` (reply_text.zig:36).
#[must_use]
pub fn shared_openers() -> Openers<'static> {
    Openers {
        calls: &CALLS,
        leads: &SHARED_LEADS,
    }
}

/// Upstream: `reply.mm_openers` (reply_text.zig:40).
#[must_use]
pub fn mm_openers() -> Openers<'static> {
    Openers {
        calls: &MM_CALLS,
        leads: &MM_LEADS,
    }
}

/// The openers for a server's markers: MiniMax-M3's block only where the
/// markers are MiniMax-M3's.
///
/// Upstream: `openersOf` (reply_text.zig:43), taking the close marker so the
/// host seam needs no `Markers` copy.
#[must_use]
pub fn openers_for_markers(close: &str) -> Openers<'static> {
    if close == MM_CLOSE {
        mm_openers()
    } else {
        shared_openers()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    Call,
    Wait,
    Prose,
}

/// Whether the text after an opener is a call's payload, may still become
/// one, or is prose that names the opener.
///
/// Upstream: `reply.payloadOf` (reply_text.zig:45). `start` always asks with
/// `finished = true`, so the wait branch is unreachable from it, but the
/// three-way decision is kept word for word.
fn payload_of(rest: &str, openers: &Openers<'_>, which: usize, finished: bool) -> Decision {
    let leads = openers.leads.get(which).copied().unwrap_or(&[]);
    if leads.is_empty() {
        return Decision::Call;
    }
    let body = rest.trim_start_matches([' ', '\t', '\r', '\n']);
    for lead in leads {
        if body.starts_with(lead) {
            return Decision::Call;
        }
    }
    if !finished {
        for lead in leads {
            if lead.starts_with(body) {
                return Decision::Wait;
            }
        }
    }
    Decision::Prose
}

/// The first byte of a suffix made only of whole call envelopes and
/// whitespace, or `None` when anything else remains.
///
/// Upstream: `start` (reply_tool_tail.zig:5). Markdown code spans and fences
/// are skipped through the shared scanner, an opener whose payload is prose
/// is stepped past, and an envelope that never closes refuses the tail.
#[must_use]
pub fn start(text: &str, openers: Openers<'_>) -> Option<usize> {
    let mut pos: usize = 0;
    let mut tail: Option<usize> = None;
    let mut code = Scanner::default();
    loop {
        let mut next: Option<usize> = None;
        let mut which: usize = 0;
        for (i, c) in openers.calls.iter().enumerate() {
            if let Some(at) = find_tag(text, pos, c.0) {
                if next.is_none_or(|n| at < n) {
                    next = Some(at);
                    which = i;
                }
            }
        }
        let Some(at) = next else {
            return if py_strip(&text[pos..]).is_empty() {
                tail
            } else {
                None
            };
        };
        if let Status::Skip(end) = code.check(text.as_bytes(), at, true) {
            tail = None;
            pos = end;
            continue;
        }
        let tags = openers.calls[which];
        let payload = at + tags.0.len();
        if payload_of(&text[payload..], &openers, which, true) != Decision::Call {
            tail = None;
            pos = payload;
            continue;
        }
        let end = find_tag(text, payload, tags.1)?;
        if tail.is_none() || !py_strip(&text[pos..at]).is_empty() {
            tail = Some(at);
        }
        pos = end + tags.1.len();
        code.jump_to(pos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN_JSON: &str =
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"example\"}}</tool_call>";
    const QWEN_XML: &str = "<tool_call>\n<function=lookup>\n<parameter=q>\nexample\n</parameter>\n</function>\n</tool_call>";
    const GLM_XML: &str =
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>example</arg_value></tool_call>";
    const GEMMA_CALL: &str = "<|tool_call>call:lookup{q:<|\"|>example<|\"|>}<tool_call|>";
    const GEMMA_COLON: &str = "<|tool_call>:lookup{q:<|\"|>example<|\"|>}<tool_call|>";
    const DSML_TC: &str = "<\u{ff5c}DSML\u{ff5c}tool_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\"><\u{ff5c}DSML\u{ff5c}parameter name=\"q\" string=\"true\">example</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke></\u{ff5c}DSML\u{ff5c}tool_calls>";
    const DSML_CALLS: &str = "<\u{ff5c}DSML\u{ff5c} calls><\u{ff5c}DSML\u{ff5c} invoke name=\"lookup\"><\u{ff5c}DSML\u{ff5c} parameter name=\"q\" string=\"true\">example</\u{ff5c}DSML\u{ff5c} parameter></\u{ff5c}DSML\u{ff5c} invoke></\u{ff5c}DSML\u{ff5c} calls>";
    const DSML_FC: &str = "<\u{ff5c}DSML\u{ff5c}function_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\"><\u{ff5c}DSML\u{ff5c} parameter name=\"q\" string=\"true\">example</\u{ff5c}DSML\u{ff5c} parameter></\u{ff5c}DSML\u{ff5c}invoke></\u{ff5c}DSML\u{ff5c}function_calls>";
    const LFM_PY: &str = "<|tool_call_start|>[lookup(q='example')]<|tool_call_end|>";
    const LFM_JSON: &str =
        "<|tool_call_start|>[{\"name\":\"lookup\",\"arguments\":{\"q\":\"example\"}}]<|tool_call_end|>";
    const MM_CALL: &str = "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"lookup\">]<]minimax[>[<q>example]<]minimax[>[</q>]<]minimax[>[</invoke>]<]minimax[>[</tool_call>";

    /// Upstream: `tool_parse_visibility_test.zig:148-149` — a call inside a
    /// fenced block is reasoning text, not a liftable tail call.
    #[test]
    fn a_fenced_tail_call_is_not_a_whole_call_suffix() {
        let tail = "Thought.\n```xml\n<tool_call>lookup<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>\n```";
        assert_eq!(start(tail, shared_openers()), None);
    }

    /// Upstream: `think_tool_tail_test.zig:124-155`'s eleven formats — each
    /// whole tail call lifts at its opener, trailing whitespace keeps the
    /// envelope a suffix, later prose/answer/reasoning refuses the lift, and
    /// a partial envelope is left as reasoning.
    #[test]
    fn every_call_format_lifts_only_as_a_whole_trailing_suffix() {
        let cases: [(&str, Openers<'static>); 11] = [
            (QWEN_JSON, shared_openers()),
            (QWEN_XML, shared_openers()),
            (GLM_XML, shared_openers()),
            (GEMMA_CALL, shared_openers()),
            (GEMMA_COLON, shared_openers()),
            (DSML_TC, shared_openers()),
            (DSML_CALLS, shared_openers()),
            (DSML_FC, shared_openers()),
            (LFM_PY, shared_openers()),
            (LFM_JSON, shared_openers()),
            (MM_CALL, mm_openers()),
        ];
        for (call, openers) in cases {
            let one = format!("Plan.\n{call}");
            assert_eq!(start(&one, openers), Some(6), "one call {call}");
            assert_eq!(
                start(&format!("{one}\n \t\u{3000}"), openers),
                Some(6),
                "trailing whitespace {call}"
            );
            let two = format!("Plan.\n{call} \n{call}\n\t");
            assert_eq!(start(&two, openers), Some(6), "two calls {call}");
            for after in ["\n\nDone.", "\u{200b}", "\nMore reasoning."] {
                assert_eq!(
                    start(&format!("{one}{after}"), openers),
                    None,
                    "later text {after:?} keeps {call} in reasoning"
                );
            }
            let partial = &call[..call.len() - 3];
            assert_eq!(
                start(&format!("Plan.\n{partial}"), openers),
                None,
                "partial call {call}"
            );
        }
    }

    /// Upstream: `think_tool_tail_test.zig:178-188` — an earlier mentioned
    /// call stays reasoning before a final real call, which alone is the tail.
    #[test]
    fn an_earlier_mentioned_call_leaves_only_the_final_call_as_tail() {
        let cases: [(&str, Openers<'static>); 11] = [
            (QWEN_JSON, shared_openers()),
            (QWEN_XML, shared_openers()),
            (GLM_XML, shared_openers()),
            (GEMMA_CALL, shared_openers()),
            (GEMMA_COLON, shared_openers()),
            (DSML_TC, shared_openers()),
            (DSML_CALLS, shared_openers()),
            (DSML_FC, shared_openers()),
            (LFM_PY, shared_openers()),
            (LFM_JSON, shared_openers()),
            (MM_CALL, mm_openers()),
        ];
        for (call, openers) in cases {
            let text = format!("Example: {call}\nStill reasoning.\n{call}");
            let want = text.rfind(call).unwrap();
            assert_eq!(start(&text, openers), Some(want), "final call {call}");
        }
    }

    /// Port-added: code spans/fences skip a quoted opener to reach the real
    /// call, payload leads separate prose naming Gemma/LFM openers from a
    /// call, and a closer without an opener is ordinary text.
    #[test]
    fn code_spans_payload_leads_and_bare_closers() {
        let openers = shared_openers();
        let quoted = format!("Note `<tool_call>` markup.\n{QWEN_JSON}");
        assert_eq!(start(&quoted, openers), Some(27));
        let fenced = format!("```\n{QWEN_JSON}\n```\n{QWEN_JSON}");
        assert_eq!(start(&fenced, openers), Some(fenced.rfind(QWEN_JSON).unwrap()));
        assert_eq!(start("`<tool_call>` only", openers), None);
        // Gemma's opener takes a `call:`/`:` lead: prose after it is not a call
        assert_eq!(start("<|tool_call>prose", openers), None);
        assert_eq!(start(GEMMA_CALL, openers), Some(0));
        assert_eq!(start(GEMMA_COLON, openers), Some(0));
        // Qwen has no lead: its opener always begins a call payload
        assert_eq!(start(QWEN_JSON, openers), Some(0));
        // a closer alone is not an envelope
        assert_eq!(start("just </tool_call> prose", openers), None);
        // openers_for_markers picks MiniMax's block only for its close marker
        assert_eq!(openers_for_markers(MM_CLOSE).calls.len(), 7);
        assert_eq!(
            openers_for_markers("</think>").calls.len(),
            CALLS.len()
        );
        assert_eq!(start(MM_CALL, openers_for_markers(MM_CLOSE)), Some(0));
        // under the shared openers the same text only finds its inner <tool_call>
        assert_ne!(start(MM_CALL, openers_for_markers("</think>")), Some(0));
    }
}
