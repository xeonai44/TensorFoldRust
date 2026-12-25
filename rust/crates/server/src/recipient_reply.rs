//! Replies written as messages to recipients:
//! `<|start|>assistant to=R<|message|>body<|eom|>`, the last one `<|eot|>`.
//!
//! Port of `zig/src/server/recipient_reply.zig` (270 lines). The reader keeps
//! owned strings instead of borrows into the reply, and the model text is a
//! small [`ModelText`] trait mirroring `model_text.Text`'s vtable.

use crate::reply_text::{find_tag, partial_tag, py_lstrip, py_rstrip, py_strip};
use crate::tool_specs::tool_name;
use serde_json::Value;

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const ENDS: [&str; 2] = ["<|eom|>", "<|eot|>"];
const CLOSERS: [&str; 3] = ["<|eom|>", "<|eot|>", "<|start|>"];
const BLOCK: &str = "<atem:function_calls>";
const BLOCK_CLOSE: &str = "</atem:function_calls>";
const INVOKE: &str = "<atem:invoke name=\"";
const INVOKE_CLOSE: &str = "</atem:invoke>";
const PARAMETER: &str = "<atem:parameter name=\"";
const PARAMETER_CLOSE: &str = "</atem:parameter>";

/// The model text operations `detect` and `Reading::of` read, upstream's
/// `model_text.Text` vtable subset.
pub trait ModelText {
    fn token_id(&self, piece: &str) -> Option<u32>;
    fn template_source(&self) -> &str;
    fn decode(&self, ids: &[u32]) -> String;
}

/// Whether replies take this form: every marker is one token and the
/// template writes `to=self` messages.
///
/// Upstream: `recipient_reply.zig:25  pub fn detect`.
pub fn detect<M: ModelText + ?Sized>(text: &M) -> bool {
    for marker in [START, MESSAGE, ENDS[0], ENDS[1]] {
        if text.token_id(marker).is_none() {
            return false;
        }
    }
    text.template_source().contains("to=self")
}


impl ModelText for crate::state::Text {
    fn token_id(&self, piece: &str) -> Option<u32> {
        self.tokenizer.special_token_id(piece)
    }

    fn template_source(&self) -> &str {
        self.template.source()
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids)
    }
}

/// How the text ends: still streaming, at the model's end token, cut by
/// max_tokens, or at a stop string.
///
/// Upstream: `recipient_reply.zig:33  pub const End`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Streaming,
    Ended,
    Cut,
    Stopped,
}

/// `self` is reasoning; `user`, `commentary` and no recipient are the answer;
/// any other recipient is a tool call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Reasoning,
    Answer,
    Call,
}

/// The recipient a message header names (`to=R`); `None`: none.
///
/// Upstream: `recipient_reply.zig:42  fn recipientOf`.
fn recipient_of(header: &str) -> Option<&str> {
    let at = header.find("to=")?;
    let rest = &header[at + 3..];
    let end = rest.find([' ', '\t', '\r', '\n']).unwrap_or(rest.len());
    Some(&rest[..end])
}

/// Upstream: `recipient_reply.zig:49  fn kindOf`.
fn kind_of(header: &str) -> Kind {
    let Some(r) = recipient_of(header) else {
        return Kind::Answer;
    };
    if r == "self" {
        return Kind::Reasoning;
    }
    if r.is_empty() || r == "user" || r == "commentary" {
        return Kind::Answer;
    }
    Kind::Call
}

/// The template's attribute escapes (`esc_attr`) undone.
///
/// Upstream: `recipient_reply.zig:57  fn unescape`.
fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    const ESCAPES: [(&str, &str); 5] = [
        ("&amp;", "&"),
        ("&quot;", "\""),
        ("&#39;", "'"),
        ("&lt;", "<"),
        ("&gt;", ">"),
    ];
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    'outer: while i < bytes.len() {
        for (from, to) in ESCAPES {
            if s[i..].starts_with(from) {
                out.extend_from_slice(to.as_bytes());
                i += from.len();
                continue 'outer;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).expect("valid UTF-8 preserved by escapes")
}

/// The offered tool's spelling of `name`, as tool_parse matches a call's
/// name; `None`: not offered.
///
/// Upstream: `recipient_reply.zig:75  fn offered`.
fn offered(name: &str, tools: &[Value]) -> Option<String> {
    for tool in tools {
        let spelled = tool_name(tool);
        if !spelled.is_empty() && spelled.eq_ignore_ascii_case(name) {
            return Some(spelled);
        }
    }
    None
}

/// A call message as the `<tool_call>` markup tool_parse reads, a cut one
/// left open; `None`: keep the model's text.
///
/// Upstream: `recipient_reply.zig:85  pub fn calls`.
pub fn calls(
    body: &str,
    recipient: &str,
    tools: &[Value],
    end: End,
) -> Option<String> {
    if tools.is_empty() || end == End::Stopped {
        return None;
    }
    let cut = end == End::Cut;
    let lead = py_lstrip(body);
    if !lead.starts_with(BLOCK) && !(cut && BLOCK.starts_with(lead)) {
        return None;
    }
    let mut out = String::new();
    let mut pos: usize = 0;
    while let Some(s) = find_tag(body, pos, INVOKE) {
        let from = s + INVOKE.len();
        let Some(q_rel) = body[from..].find("\">") else {
            break; // its name is still being written
        };
        let q = from + q_rel;
        let raw_name = unescape(&body[from..q]);
        let name = offered(&raw_name, tools)?;
        let close = body[q..].find(INVOKE_CLOSE).map(|at| at + q);
        let stop = close.unwrap_or(body.len());
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&format!("<tool_call>\n<function={name}>\n"));
        let mut p = q + 2;
        while let Some(ps) = find_tag(&body[..stop], p, PARAMETER) {
            let pfrom = ps + PARAMETER.len();
            let Some(pq_rel) = body[..stop][pfrom..].find("\">") else {
                break; // a cut name
            };
            let pq = pfrom + pq_rel;
            let value_start = pq + 2;
            let pe = body[..stop][value_start..]
                .find(PARAMETER_CLOSE)
                .map(|at| at + value_start);
            let value_end = match pe {
                Some(e) => e,
                None => stop
                    - if cut {
                        partial_tag(&body[value_start..stop], PARAMETER_CLOSE)
                    } else {
                        0
                    },
            };
            let value = &body[value_start..value_end];
            out.push_str(&format!(
                "<parameter={}>\n{}",
                unescape(&body[pfrom..pq]),
                value
            ));
            if pe.is_none() && cut {
                return Some(out); // a cut value: its closers never came
            }
            out.push_str("\n</parameter>\n");
            p = pe.unwrap_or(stop);
        }
        if close.is_none() && cut {
            return Some(out); // cut between its parameters
        }
        out.push_str("</function>\n");
        pos = if let Some(c) = close {
            c + INVOKE_CLOSE.len()
        } else {
            stop
        };
        if cut
            && find_tag(body, pos, INVOKE).is_none()
            && find_tag(body, pos, BLOCK_CLOSE).is_none()
        {
            return Some(out); // block open
        }
        out.push_str("</tool_call>");
    }
    if out.is_empty() && cut && find_tag(body, 0, BLOCK_CLOSE).is_none() {
        // cut before its invoke names it
        let name = offered(recipient, tools)?;
        return Some(format!("<tool_call>\n<function={name}>\n"));
    }
    if out.is_empty() { None } else { Some(out) }
}

/// The open message of a reply being read: its kind, recipient and body
/// start, how far it was scanned and sent.
#[derive(Clone, Debug, Default)]
struct Open {
    kind: Option<Kind>,
    recipient: String,
    b0: usize,
    scan: usize,
    sent: usize,
    begun: bool,
}

/// The longest closer less a byte: a closer that began before a scan's end
/// is found from this far back.
const REACH: usize = {
    let mut n = 0;
    let mut i = 0;
    while i < CLOSERS.len() {
        let len = CLOSERS[i].len();
        if len > n {
            n = len;
        }
        i += 1;
    }
    n - 1
};

/// A message's new text since the last call, its end's whitespace held back
/// (the finished reply strips it).
///
/// Upstream: `recipient_reply.zig:173  fn grow`.
fn grow(out: &mut String, o: &mut Open, text: &str) {
    let body = py_rstrip(text);
    let mut piece = if o.sent <= body.len() {
        &body[o.sent..]
    } else {
        ""
    };
    o.sent = o.sent.max(body.len());
    if !o.begun {
        piece = py_lstrip(piece);
        if piece.is_empty() {
            return;
        }
        o.begun = true;
        if !out.is_empty() {
            out.push_str("\n\n");
        }
    }
    out.push_str(piece);
}

/// (reasoning, answer) so far; a stream holds back open headers, calls and
/// partial markers, so each split grows.
///
/// Upstream: `reply_text.zig`'s `Split`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Split {
    pub reasoning: String,
    pub answer: String,
}

/// How one chat's reply reads: the message its prompt left open, the
/// request's tools and thinking switch.
///
/// Upstream: `recipient_reply.zig:186  pub const Reading`.
#[derive(Clone, Debug)]
pub struct Reading {
    /// The prompt after its last `<|start|>` when no end follows it
    /// (`assistant`, or `assistant to=self<|message|>`).
    pub lead: String,
    pub tools: Vec<Value>,
    /// Thinking on: `self` messages are the reasoning; off, they stay out of
    /// the reply.
    pub reasoning: bool,
    /// What a streamed reply's text gave so far.
    pub st: State,
}

impl Default for Reading {
    fn default() -> Reading {
        Reading {
            lead: String::new(),
            tools: Vec::new(),
            reasoning: true,
            st: State::default(),
        }
    }
}

/// The streaming read's cursor and grown text.
///
/// Upstream: `recipient_reply.zig:199  const State`.
#[derive(Clone, Debug, Default)]
pub struct State {
    pub ready: bool,
    /// The reply read up to here: closed messages before it, or the open
    /// message's body start.
    pub at: usize,
    open: Option<Open>,
    /// A message seen.
    pub any: bool,
    /// The next header is the reply's first, which the prompt's lead begins.
    first: bool,
    reasoning: String,
    answer: String,
    /// The reply's length at the last call, and its last bytes.
    len: usize,
    tail: [u8; 32],
    tail_n: usize,
}

impl Reading {
    /// Upstream: `recipient_reply.zig:216  pub fn of`.
    pub fn of<M: ModelText + ?Sized>(
        text: &M,
        prompt: &[u32],
        tools: &[Value],
        thinking: bool,
    ) -> Reading {
        let mut r = Reading {
            tools: tools.to_vec(),
            reasoning: thinking,
            ..Reading::default()
        };
        let Some(id) = text.token_id(START) else {
            return r;
        };
        let Some(at) = prompt.iter().rposition(|&t| t == id) else {
            return r;
        };
        let lead = text.decode(&prompt[at + 1..]);
        for e in ENDS {
            if lead.contains(e) {
                return r;
            }
        }
        r.lead = lead;
        r
    }

    /// A fresh read: new lists (an earlier split's text stays as it was),
    /// the lead's open message if it has one.
    ///
    /// Upstream: `recipient_reply.zig:232  fn restart`.
    fn restart(&mut self) {
        self.st = State {
            ready: true,
            first: true,
            ..State::default()
        };
        let Some(m) = find_tag(&self.lead, 0, MESSAGE) else {
            return;
        };
        let mut header = &self.lead[..m];
        if let Some(rest) = header.strip_prefix(START) {
            header = rest;
        }
        self.st.open = Some(Open {
            kind: Some(kind_of(header)),
            recipient: recipient_of(header).unwrap_or("").to_string(),
            b0: 0,
            scan: 0,
            sent: 0,
            begun: false,
        });
        self.st.any = true;
        self.st.first = false;
    }

    /// Whether `reply` is the last call's reply grown (else the read starts
    /// over).
    ///
    /// Upstream: `recipient_reply.zig:244  fn grew`.
    fn grew(&self, reply: &str) -> bool {
        let st = &self.st;
        if !st.ready || reply.len() < st.len {
            return false;
        }
        reply
            .as_bytes()
            .get(st.len - st.tail_n..st.len)
            .is_some_and(|tail| tail == &st.tail[..st.tail_n])
    }

    /// Upstream: `recipient_reply.zig:251  fn mark`.
    fn mark(&mut self, reply: &str) {
        self.st.len = reply.len();
        self.st.tail_n = reply.len().min(self.st.tail.len());
        let start = reply.len() - self.st.tail_n;
        self.st.tail[..self.st.tail_n].copy_from_slice(&reply.as_bytes()[start..]);
    }

    /// A reply with no header at its start (none in the prompt's lead): all
    /// of it is the answer, streamed as it comes.
    ///
    /// Upstream: `recipient_reply.zig:259  fn plain`.
    fn plain(&self, reply: &str, end: End) -> Option<String> {
        if self.st.any {
            return None;
        }
        let p = py_lstrip(reply);
        if p.starts_with("<|") || p.starts_with("to=") {
            return None;
        }
        if end == End::Streaming
            && (p.is_empty() || "<|".starts_with(p) || "to=".starts_with(p))
        {
            return Some(String::new());
        }
        Some(py_strip(p).to_string())
    }

    fn body(
        &mut self,
        o: &mut Open,
        text: &str,
        done: bool,
        as_end: End,
    ) {
        match o.kind.unwrap_or(Kind::Answer) {
            Kind::Reasoning => {
                if self.reasoning {
                    grow(&mut self.st.reasoning, o, text);
                }
            }
            Kind::Answer => grow(&mut self.st.answer, o, text),
            Kind::Call => {
                if done && !o.begun {
                    let piece = calls(text, &o.recipient, &self.tools, as_end)
                        .unwrap_or_else(|| text.to_string());
                    grow(&mut self.st.answer, o, &piece);
                }
            }
        }
    }

    /// (reasoning, answer) so far; a stream holds back open headers, calls
    /// and partial markers, so each split grows.
    ///
    /// Upstream: `recipient_reply.zig:270  pub fn split`.
    pub fn split(&mut self, reply: &str, end: End) -> Split {
        if !self.grew(reply) {
            self.restart();
        }
        self.mark(reply);
        if let Some(p) = self.plain(reply, end) {
            return Split {
                reasoning: String::new(),
                answer: p,
            };
        }
        loop {
            if self.st.open.is_none() {
                let Some(m) = find_tag(reply, self.st.at, MESSAGE) else {
                    break;
                };
                let raw = &reply[self.st.at..m];
                let mut header = if self.st.first {
                    format!("{}{raw}", self.lead)
                } else {
                    raw.to_string()
                };
                if let Some(rest) = header.strip_prefix(START) {
                    header = rest.to_string();
                }
                self.st.first = false;
                self.st.any = true;
                let open = Open {
                    kind: Some(kind_of(&header)),
                    recipient: recipient_of(&header).unwrap_or("").to_string(),
                    b0: m + MESSAGE.len(),
                    scan: m + MESSAGE.len(),
                    sent: 0,
                    begun: false,
                };
                self.st.open = Some(open);
                self.st.at = m + MESSAGE.len();
            }
            let mut o = self.st.open.take().expect("opened above");
            let mut b1 = reply.len();
            let mut next = reply.len();
            let mut closed = false;
            for e in CLOSERS {
                if let Some(at) = find_tag(&reply[..b1], o.scan, e) {
                    b1 = at;
                    next = if e == START { at } else { at + e.len() };
                    closed = true;
                }
            }
            if closed {
                let text = reply[o.b0..b1].to_string();
                self.body(&mut o, &text, true, End::Ended);
                self.st.open = None;
                self.st.at = next;
                continue;
            }
            o.scan = o.b0.max(reply.len().saturating_sub(REACH));
            if end == End::Streaming {
                let mut held: usize = 0;
                for e in CLOSERS {
                    held = held.max(partial_tag(&reply[o.b0..], e));
                }
                let text = reply[o.b0..reply.len() - held].to_string();
                self.body(&mut o, &text, false, end);
            } else {
                let text = reply[o.b0..].to_string();
                self.body(&mut o, &text, true, end);
            }
            self.st.open = Some(o);
            break;
        }
        if !self.st.any && end != End::Streaming {
            // no message markup at all; a header the reply was cut in is no answer
            let p = py_strip(reply);
            return Split {
                reasoning: String::new(),
                answer: if p.starts_with("to=") {
                    String::new()
                } else {
                    p.to_string()
                },
            };
        }
        Split {
            reasoning: self.st.reasoning.clone(),
            answer: self.st.answer.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const MUSE_MARKERS: [&str; 4] = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];
    const MUSE_TEMPLATE: &str =
        "{%- set reasoning_effort_map = {'low': 8, 'xhigh': 512} -%}{{- '<|start|>assistant to=self<|message|>' -}}";

    struct Text {
        harmony: bool,
        template: &'static str,
    }

    impl ModelText for Text {
        fn token_id(&self, piece: &str) -> Option<u32> {
            let markers: &[&str] = if self.harmony {
                &[
                    "<|start|>",
                    "<|message|>",
                    "<|channel|>",
                    "<|end|>",
                    "<|return|>",
                    "<|call|>",
                ]
            } else {
                &MUSE_MARKERS
            };
            markers
                .iter()
                .position(|m| *m == piece)
                .map(|k| 300 + k as u32)
        }

        fn template_source(&self) -> &str {
            self.template
        }

        fn decode(&self, ids: &[u32]) -> String {
            let mut out = String::new();
            for &id in ids {
                out.push(char::from_u32(id).unwrap_or('\u{fffd}'));
            }
            out
        }
    }

    fn atem(city: &str, days: &str) -> String {
        format!(
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">{city}</atem:parameter>\n<atem:parameter name=\"days\">{days}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
        )
    }

    fn weather_tools() -> Vec<Value> {
        let v = json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    }
                }
            }
        }]);
        v.as_array().cloned().expect("array")
    }

    /// Mirrors `recipient_reply_test.zig:21`.
    #[test]
    fn detected_from_the_markers_and_the_template_never_for_harmonys_tokens() {
        let muse = Text {
            harmony: false,
            template: MUSE_TEMPLATE,
        };
        let harmony = Text {
            harmony: true,
            template: "{{- '<|start|>assistant<|channel|>commentary to=functions.' ~ name ~ '<|message|>' -}}",
        };
        assert!(detect(&muse));
        assert!(!detect(&harmony));
    }

    fn call_reply() -> String {
        format!(
            " to=self<|message|>Two forecasts are needed.<|eom|><|start|>assistant to=commentary<|message|>Checking both.<|eom|><|start|>assistant to=get_weather<|message|>{}<|eom|><|start|>assistant to=get_weather<|message|>{}<|eot|>",
            atem("Paris", "3"),
            atem("Oslo", "1")
        )
    }

    /// Mirrors `recipient_reply_test.zig:71`.
    #[test]
    fn a_split_while_streaming_only_grows_holds_calls_back_and_the_finished_split_extends_it() {
        let reply_all = call_reply();
        let reply = &reply_all[..reply_all.len() - "<|eot|>".len()];
        let mut reading = Reading {
            lead: "assistant".into(),
            tools: weather_tools(),
            reasoning: true,
            st: State::default(),
        };
        let done = reading.split(reply, End::Ended);
        assert_eq!(done.reasoning, "Two forecasts are needed.");
        let want = "Checking both.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n1\n</parameter>\n</function>\n</tool_call>".to_string();
        assert_eq!(done.answer, want);
        let mut last = Split::default();
        for n in 1..=reply.len() {
            let s = reading.split(&reply[..n], End::Streaming);
            assert!(s.reasoning.starts_with(&last.reasoning));
            assert!(s.answer.starts_with(&last.answer));
            assert!(!s.answer.contains("<|") && !s.answer.contains("atem"));
            assert!(done.answer.starts_with(&s.answer));
            last = s;
        }
        assert!(!last.answer.contains("Oslo")); // the open call waits for the reply's end
        assert_eq!(reading.split(" plain ", End::Ended).answer, "plain");
    }

    /// Mirrors `recipient_reply_test.zig:98`.
    #[test]
    fn atem_calls_become_openai_calls_with_schema_typed_arguments() {
        let tools = weather_tools();
        let body = atem("Rio de Janeiro", "4");
        let converted = calls(&body, "get_weather", &tools, End::Ended).expect("calls");
        let parsed = crate::tool_parse::parse(&converted, &tools, None);
        assert_eq!(parsed.content, "");
        let f = &parsed.calls.expect("calls")[0]["function"];
        assert_eq!(f["name"], "get_weather");
        assert_eq!(f["arguments"], "{\"city\":\"Rio de Janeiro\",\"days\":4}");
        let amp = json!([{"type": "function", "function": {"name": "a&b"}}]);
        let amp_tools = amp.as_array().cloned().expect("array");
        let named = calls(
            "<atem:function_calls>\n<atem:invoke name=\"a&amp;b\">\n</atem:invoke>",
            "a&b",
            &amp_tools,
            End::Ended,
        )
        .expect("named");
        assert_eq!(
            named,
            "<tool_call>\n<function=a&b>\n</function>\n</tool_call>"
        );
        assert!(calls("no calls here", "get_weather", &tools, End::Ended).is_none());
    }

    /// Mirrors `recipient_reply_test.zig:313`.
    #[test]
    fn a_streamed_read_goes_on_from_the_last_call_and_equals_a_fresh_read_at_every_length() {
        let tools = weather_tools();
        let chat = " to=self<|message|>The sky question is simple.<|eom|><|start|>assistant to=user<|message|>Blue sky.<|eot|>";
        let call = call_reply();
        let spaced =
            " to=self<|message|>Think.\n\nMore.\n\n<|eom|><|start|>assistant to=user<|message|>Done. \n<|eot|>";
        let partial = " to=self<|message|>x<|eo";
        for reply in [chat, call.as_str(), partial, spaced] {
            for lead in ["assistant", "assistant to=self<|message|>"] {
                let mut going = Reading {
                    lead: lead.into(),
                    tools: tools.clone(),
                    reasoning: true,
                    st: State::default(),
                };
                for n in 1..=reply.len() {
                    let mut fresh = Reading {
                        lead: lead.into(),
                        tools: tools.clone(),
                        reasoning: true,
                        st: State::default(),
                    };
                    let want = fresh.split(&reply[..n], End::Streaming);
                    let got = going.split(&reply[..n], End::Streaming);
                    assert_eq!(want.reasoning, got.reasoning);
                    assert_eq!(want.answer, got.answer);
                    for t in [&got.reasoning, &got.answer] {
                        assert!(t.is_empty() || !t.chars().next_back().is_some_and(char::is_whitespace));
                    }
                }
                for end in [End::Ended, End::Cut] {
                    let mut fresh = Reading {
                        lead: lead.into(),
                        tools: tools.clone(),
                        reasoning: true,
                        st: State::default(),
                    };
                    let mut done = going.clone();
                    let want = fresh.split(reply, end);
                    let got = done.split(reply, end);
                    assert_eq!(want.reasoning, got.reasoning);
                    assert_eq!(want.answer, got.answer);
                }
            }
        }
    }

    /// Mirrors `recipient_reply_test.zig:350`.
    #[test]
    fn a_reply_with_no_markup_streams_as_it_comes_and_one_that_may_still_be_a_header_waits() {
        let mut r = Reading {
            lead: "assistant".into(),
            ..Reading::default()
        };
        let reply = " Blue sky, mostly. ";
        let mut last = String::new();
        for n in 1..=reply.len() {
            let s = r.split(&reply[..n], End::Streaming).answer;
            assert!(s.starts_with(&last));
            assert!("Blue sky, mostly.".starts_with(&s));
            last = s;
        }
        assert_eq!(
            r.split(&reply[..reply.len() - 2], End::Streaming).answer,
            "Blue sky, mostly"
        );
        assert_eq!(r.split(reply, End::Ended).answer, "Blue sky, mostly.");
        let mut h = Reading {
            lead: "assistant".into(),
            ..Reading::default()
        };
        for p in [" t", " to", " to=se", " <"] {
            assert_eq!(h.split(p, End::Streaming).answer, "");
        }
        assert_eq!(
            h.split(" to=user<|message|>hi", End::Streaming).answer,
            "hi"
        );
    }

    /// Port-added: `Reading::of` finds the prompt's last open message through
    /// the model text trait, and ignores a lead that already ended.
    #[test]
    fn reading_of_finds_the_prompts_last_open_message() {
        let text = Text {
            harmony: false,
            template: MUSE_TEMPLATE,
        };
        let id = text.token_id(START).expect("marker");
        let prompt = vec![1, id, 'a' as u32, 's' as u32];
        let r = Reading::of(&text, &prompt, &[], true);
        assert_eq!(r.lead, "as");
        let ended = vec![
            id,
            'a' as u32,
            '<' as u32,
            '|' as u32,
        ];
        // The prompt has no full end marker: still accepted as a lead.
        assert_eq!(Reading::of(&text, &ended, &[], false).lead, "a<|");
    }
}
