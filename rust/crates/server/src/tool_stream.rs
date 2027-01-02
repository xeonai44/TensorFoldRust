//! Tool calls while they are written: XML calls as argument deltas, and
//! the one-call policy's text filter.
//!
//! Port of `zig/src/server/tool_stream.zig` (404 lines): the Streamer that
//! turns a growing reply into tool_call deltas (its XML argument fragments
//! matching what the finished parser produces), the TextFilter that hides
//! call markup from streamed prose, and the `parallel_tool_calls: false`
//! policy built on it.

use crate::reply_code::{Scanner, Status};
use crate::reply_text::{after_chars, char_count, find_tag, is_space_byte, py_lstrip, py_rstrip, py_strip};
use crate::tool_params::{self, Schemas};
use crate::tool_dsml;
use crate::tool_dsml_stream::{self, Dsml};
use crate::tool_glm_stream::{self, Glm};
use crate::tool_json_close::Closer;
use crate::tool_minimax;
use crate::tool_parse::{self, wrap_calls, zig_stringify, CLOSER, OPENER};
use serde_json::{json, Value};
use std::collections::HashMap;

/// `\s*<TAG=([^>\n]+)>\n?` at the start of `rest`: the name and the bytes
/// matched. Upstream: `opening` (tool_stream.zig:20).
fn opening<'a>(rest: &'a str, tag: &str) -> Option<(&'a str, usize, bool)> {
    let b = rest.as_bytes();
    let mut i = 0;
    while i < b.len() && is_space_byte(b[i]) {
        i += 1;
    }
    if !rest[i..].starts_with(tag) {
        return None;
    }
    i += tag.len();
    let start = i;
    while i < b.len() && b[i] != b'>' && b[i] != b'\n' {
        i += 1;
    }
    if i == start || i >= b.len() || b[i] != b'>' {
        return None;
    }
    let name = &rest[start..i];
    i += 1;
    let newline = i < b.len() && b[i] == b'\n';
    Some((name, i + usize::from(newline), newline))
}

/// `\s*TEXT` at the start of `rest`: bytes matched. Upstream: `closing`
/// (tool_stream.zig:31).
fn closing(rest: &str, text: &str) -> Option<usize> {
    let b = rest.as_bytes();
    let mut i = 0;
    while i < b.len() && is_space_byte(b[i]) {
        i += 1;
    }
    if rest[i..].starts_with(text) {
        Some(i + text.len())
    } else {
        None
    }
}

/// `rest` after spaces is empty, a tag's prefix, or a `<parameter=` tag
/// whose name is still arriving. Upstream: `moreTag` (tool_stream.zig:43).
fn more_tag(rest: &str) -> bool {
    let b = rest.as_bytes();
    let mut i = 0;
    while i < b.len() && is_space_byte(b[i]) {
        i += 1;
    }
    let tail = &rest[i..];
    if tail.is_empty() {
        return true;
    }
    if "</function>".starts_with(tail) || "<parameter=".starts_with(tail) {
        return true;
    }
    tail.starts_with("<parameter=")
        && !tail[11..].bytes().any(|c| c == b'>' || c == b'\n')
}

/// Bytes of `rest` that cannot be the start of a `tail`-byte closer (Python
/// slices characters). Upstream: `trimTail` (tool_stream.zig:195).
fn trim_tail(rest: &str, tail: usize) -> usize {
    let chars = char_count(rest);
    if chars <= tail {
        return 0;
    }
    rest.len() - after_chars(rest, chars - tail).len()
}

/// The schema types whose values stream whole: everything but strings.
/// Upstream: `typedSchema` (tool_stream.zig:199).
fn typed_schema(schema: &tool_params::Schema) -> bool {
    tool_params::schema_takes_json(schema)
}

/// The stream state. Upstream: `Streamer`'s `state` enum
/// (tool_stream.zig:34).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum State {
    Outside,
    Call,
    Buffered,
    Function,
    Value,
    Closing,
    Glm,
    Dsml,
    Minimax,
    Abort,
}

/// Streams Qwen's XML calls as JSON argument deltas matching the final
/// parser. Upstream: `Streamer` (tool_stream.zig:37).
pub struct Streamer {
    pub(crate) schemas: Schemas,
    pub(crate) known: HashMap<String, String>,
    pub(crate) current: String,
    pub(crate) value_schema: tool_params::Schema,
    pub(crate) typed: bool,
    pub(crate) buffer: String,
    pub(crate) pos: usize,
    pub(crate) state: State,
    pub(crate) index: i64,
    pub(crate) args_open: bool,
    lead: bool,
    held: String,
    pub(crate) streamed: bool,
    pub(crate) searched: usize,
    pub(crate) tools: Vec<Value>,
    pub(crate) glm: Glm,
    pub(crate) buffered_start: usize,
    pub(crate) buffered_close: String,
    json_closer: Closer,
    pub(crate) cutting: bool,
    pub(crate) deferred: bool,
    dsml_start: Option<usize>,
    dsml_close: &'static str,
    dsml_searched: usize,
    dsml_seen: bool,
    pub(crate) dsml: Dsml,
    code: Scanner,
    finished: bool,
}

impl Streamer {
    /// Upstream: `init` (tool_stream.zig:38) - the offered tools' schemas
    /// and their names, lowercased to the spelling the model writes.
    pub fn new(tools: &[Value]) -> Streamer {
        let mut known: HashMap<String, String> = HashMap::new();
        for tool in tools {
            let Some(obj) = tool.as_object() else { continue };
            let spec = match obj.get("function") {
                Some(Value::Object(f)) => f,
                _ => obj,
            };
            let name = match spec.get("name") {
                Some(n) if crate::pyrepr::truthy(n) => crate::tool_specs::py_str(n),
                _ => String::new(),
            };
            if name.is_empty() {
                continue;
            }
            known.insert(name.to_ascii_lowercase(), name);
        }
        Streamer {
            schemas: tool_params::schemas(tools),
            known,
            current: String::new(),
            value_schema: tool_params::empty_schema(),
            typed: false,
            buffer: String::new(),
            pos: 0,
            state: State::Outside,
            index: -1,
            args_open: false,
            lead: false,
            held: String::new(),
            streamed: false,
            searched: 0,
            tools: tools.to_vec(),
            glm: Glm::default(),
            buffered_start: 0,
            buffered_close: String::new(),
            json_closer: Closer::default(),
            cutting: false,
            deferred: false,
            dsml_start: None,
            dsml_close: "",
            dsml_searched: 0,
            dsml_seen: false,
            dsml: Dsml::default(),
            code: Scanner::default(),
            finished: false,
        }
    }

    /// Whether any delta went out: the parse cannot take them back.
    /// Upstream: the `streamed` field (tool_stream.zig:48).
    pub fn streamed(&self) -> bool {
        self.streamed
    }

    /// The deltas the reply's `text` (its whole answer so far) adds.
    /// Upstream: `feed` (tool_stream.zig:70).
    pub fn feed(&mut self, text: &str, out: &mut Vec<Value>) {
        while self.state != State::Abort {
            let rest = &text[self.pos.min(text.len())..];
            match self.state {
                State::Outside => {
                    if self.pos == 0 {
                        let trimmed = py_strip(text);
                        if !trimmed.is_empty()
                            && (trimmed.starts_with('{')
                                || trimmed.starts_with('[')
                                || trimmed.starts_with("```"))
                        {
                            self.state = State::Abort;
                            return;
                        }
                    }
                    if let Some(start) = self.dsml_start {
                        let from = self
                            .pos
                            .max(self.dsml_searched.saturating_sub(self.dsml_close.len() - 1));
                        let Some(end) = find_tag(text, from, self.dsml_close) else {
                            self.dsml_searched = text.len();
                            return;
                        };
                        self.pos = end + self.dsml_close.len();
                        self.searched = self.pos;
                        self.dsml_start = None;
                        let parsed = tool_parse::parse(&text[start..self.pos], &self.tools, None);
                        if let Some(calls) = parsed.calls {
                            self.emit_calls(&calls, out);
                        }
                    }
                    // The answer is only ever extended, so prose already
                    // searched holds no opener (tool_stream.zig:162)
                    self.code.jump_to(self.pos);
                    if text.len() < self.searched {
                        self.searched = self.pos;
                    }
                    let from = (self.searched.saturating_sub(tool_dsml::open_max() - 1))
                        .max(self.pos)
                        .max(self.code.skip_end())
                        .min(text.len());
                    let bytes = text.as_bytes();
                    let mut at = from;
                    loop {
                        let Some(start) = bytes
                            .get(at..)
                            .and_then(|rest| rest.iter().position(|&b| b == b'<'))
                            .map(|off| at + off)
                        else {
                            self.searched = text.len();
                            return;
                        };
                        match self.code.check(bytes, start, self.finished) {
                            Status::Skip(to) => {
                                if to <= start {
                                    at = start + 1;
                                } else {
                                    at = to;
                                }
                                continue;
                            }
                            Status::Pending => {
                                self.searched = start;
                                return;
                            }
                            Status::Outside => {}
                        }
                        if let Some(sp) = tool_dsml::opened_by(&text[start..]) {
                            self.dsml_seen = true;
                            self.pos = start + sp.open.len();
                            self.dsml = Dsml {
                                sp,
                                start,
                                at: self.pos,
                                output_start: out.len(),
                                index_start: self.index,
                                streamed_start: self.streamed,
                                ..Dsml::default()
                            };
                            self.state = State::Dsml;
                            break;
                        }
                        let mm = &tool_minimax::OPEN[1..];
                        if start > 0
                            && bytes[start - 1] == b']'
                            && text[start..].starts_with(mm)
                        {
                            self.buffered_start = start - 1;
                            self.pos = start + mm.len();
                            self.state = State::Minimax;
                            break;
                        }
                        if start > 0
                            && bytes[start - 1] == b']'
                            && text[start..].len() < mm.len()
                            && mm.starts_with(&text[start..])
                        {
                            self.searched = start;
                            return;
                        }
                        if text[start..].starts_with(OPENER) {
                            self.buffered_start = start;
                            self.pos = start + OPENER.len();
                            self.glm = Glm::at(self.pos);
                            self.state = State::Call;
                            break;
                        }
                        if text[start..].starts_with("<|tool_call>") {
                            self.buffered_start = start;
                            self.buffered_close = "<tool_call|>".to_string();
                            self.pos = start + "<|tool_call>".len();
                            self.dsml_searched = self.pos;
                            if !self.give_up() {
                                return;
                            }
                            break;
                        }
                        let Some(rel) = bytes
                            .get(start + 1..)
                            .and_then(|rest| rest.iter().position(|&b| b == b'<' || b == b'>'))
                        else {
                            self.searched = start;
                            return;
                        };
                        let end = start + 1 + rel;
                        if bytes[end] == b'<' {
                            at = end;
                            continue;
                        }
                        if call_tag(&text[start + 1..end]) {
                            self.buffered_start = start;
                            self.buffered_close = format!("</{}>", &text[start + 1..end]);
                            self.pos = end + 1;
                            self.dsml_searched = self.pos;
                            if !self.give_up() {
                                return;
                            }
                            break;
                        }
                        at = end + 1;
                    }
                }
                State::Call => {
                    if let Some((raw, m_len, _)) = opening(rest, "<function=") {
                        let lower = py_strip(raw).to_ascii_lowercase();
                        let Some(name) = self.known.get(&lower).cloned() else {
                            // A function the request did not offer
                            self.buffered_close = CLOSER.to_string();
                            self.dsml_searched = self.pos;
                            if !self.give_up() {
                                return;
                            }
                            continue;
                        };
                        self.begin(&name, out);
                        self.pos += m_len;
                        self.state = State::Function;
                        continue;
                    }
                    let trimmed = py_strip(rest);
                    // GLM's header waits until its complete envelope passes the same parser as the final reply
                    if !self.dsml_seen && !trimmed.starts_with("<function=") {
                        if !self.glm_step(text, out) {
                            return;
                        }
                        continue;
                    }
                    if char_count(rest) > 256
                        || (!trimmed.is_empty() && trimmed.as_bytes()[0] != b'<')
                        || (self.dsml_seen && find_ci_from(rest, CLOSER, 0).is_some())
                    {
                        self.buffered_close = CLOSER.to_string();
                        self.dsml_searched = self.pos;
                        if !self.give_up() {
                            return;
                        }
                        continue;
                    }
                    return;
                }
                State::Buffered => {
                    let tail = self.buffered_close.clone();
                    let json_envelope = tail == CLOSER;
                    let found = if json_envelope {
                        self.json_closer.next(text)
                    } else {
                        let from = self
                            .pos
                            .max(self.dsml_searched.saturating_sub(tail.len() - 1));
                        find_ci_from(text, &tail, from)
                    };
                    let Some(end) = found else {
                        if !json_envelope {
                            self.dsml_searched = text.len();
                        }
                        return;
                    };
                    self.pos = end + tail.len();
                    self.searched = self.pos;
                    self.state = State::Outside;
                    let start = self.buffered_start;
                    let parsed =
                        tool_parse::parse(&text[start..self.pos], &self.tools, None);
                    if let Some(calls) = parsed.calls {
                        self.emit_calls(&calls, out);
                    }
                    continue;
                }
                State::Minimax => {
                    if self.buffered_start > text.len()
                        || !text[self.buffered_start..].starts_with(tool_minimax::OPEN)
                    {
                        self.pos = self.buffered_start.min(text.len());
                        self.searched = self.pos;
                        self.code.jump_to(self.pos);
                        self.state = State::Outside;
                        continue;
                    }
                    let from = self.buffered_start + tool_minimax::OPEN.len();
                    let Some(rel) = text[from..].find(tool_minimax::CLOSE) else {
                        return;
                    };
                    let end = from + rel;
                    self.pos = end + tool_minimax::CLOSE.len();
                    self.searched = self.pos;
                    self.state = State::Outside;
                    let start = self.buffered_start;
                    let converted =
                        tool_minimax::dsml(&text[start..self.pos], &self.tools);
                    let parsed = tool_parse::parse(&converted, &self.tools, None);
                    if let Some(calls) = parsed.calls {
                        self.emit_calls(&calls, out);
                    }
                    continue;
                }
                State::Glm => {
                    if !self.glm_step(text, out) {
                        return;
                    }
                    continue;
                }
                State::Dsml => {
                    if !self.dsml_step(text, out) {
                        return;
                    }
                    continue;
                }
                State::Function => {
                    while self.pos < text.len() && is_space_byte(text.as_bytes()[self.pos]) {
                        self.pos += 1;
                    }
                    let between = &text[self.pos.min(text.len())..];
                    if let Some((raw, m_len, newline)) = opening(between, "<parameter=") {
                        let key = py_strip(raw);
                        self.value_schema = tool_params::schema_of(&self.schemas, &self.current, key);
                        self.typed = typed_schema(&self.value_schema);
                        self.buffer.clear();
                        let quoted = serde_json::to_string(key).unwrap_or_default();
                        let fragment = format!(
                            "{}{quoted}{}",
                            if self.args_open { "," } else { "{" },
                            if self.typed { ":" } else { ":\"" },
                        );
                        out.push(self.args(&fragment));
                        self.args_open = true;
                        self.pos += m_len;
                        self.state = State::Value;
                        self.lead = !newline;
                        self.held = String::new();
                        continue;
                    }
                    if let Some(n) = closing(between, "</function>") {
                        out.push(self.args(if self.args_open { "}" } else { "{}" }));
                        self.pos += n;
                        self.state = State::Closing;
                        continue;
                    }
                    if more_tag(between) {
                        return;
                    }
                    // the parser rejects this envelope: its rest is text, and the next call can still stream
                    if self.args_open {
                        out.push(self.args("}"));
                        self.args_open = false;
                    }
                    self.state = State::Outside;
                    continue;
                }
                State::Value => {
                    let tail = "</parameter>";
                    let end = find_tag(rest, 0, tail);
                    let chunk = match end {
                        Some(e) => &rest[..e],
                        None => &rest[..trim_tail(rest, tail.len())],
                    };
                    self.pos += chunk.len();
                    let mut piece = format!("{}{}", self.held, chunk);
                    if self.lead && !piece.is_empty() {
                        if piece.as_bytes()[0] == b'\n' {
                            piece = piece[1..].to_string();
                        }
                        self.lead = false;
                    }
                    let keep: &str = if end.is_some() {
                        // the framing newline
                        self.held = String::new();
                        if piece.ends_with('\n') {
                            &piece[..piece.len() - 1]
                        } else {
                            &piece
                        }
                    } else {
                        // its last newline may be the framing one
                        let k = py_rstrip(&piece);
                        self.held = piece[k.len()..].to_string();
                        k
                    };
                    if self.typed {
                        self.buffer.push_str(keep);
                    } else if !keep.is_empty() {
                        out.push(self.args(&esc(keep)));
                    }
                    if end.is_none() {
                        return;
                    }
                    if self.typed {
                        let v = tool_params::decode(&self.buffer, &self.value_schema, true);
                        out.push(self.args(&zig_stringify(&v, false)));
                    } else {
                        out.push(self.args("\""));
                    }
                    self.pos += tail.len();
                    self.state = State::Function;
                }
                State::Closing => {
                    if let Some(n) = closing(rest, CLOSER) {
                        self.pos += n;
                        self.state = State::Outside;
                        continue;
                    }
                    let bytes = rest.as_bytes();
                    let mut i = 0;
                    while i < bytes.len() && is_space_byte(bytes[i]) {
                        i += 1;
                    }
                    if rest[i..].starts_with(CLOSER) {
                        return;
                    }
                    self.state = State::Outside;
                }
                State::Abort => return,
            }
        }
    }

    /// ``text`` as the bytes of a JSON string, its quotes off.
    /// Upstream: `esc` (tool_stream.zig:104).
    pub(crate) fn esc(&self, text: &str) -> String {
        esc(text)
    }

    /// The delta that opens call `name`: an XML, GLM or DSML call's header, before its arguments.
    /// Upstream: `begin` (tool_stream.zig:111).
    pub(crate) fn begin(&mut self, name: &str, out: &mut Vec<Value>) {
        self.current = name.to_string();
        self.index += 1;
        self.streamed = true;
        let head = json!({
            "index": self.index,
            "id": crate::ids::make("call_", 24),
            "type": "function",
            "function": {"name": name, "arguments": ""},
        });
        out.push(wrap_calls(head));
        self.args_open = false;
    }

    /// An envelope this stream cannot stream: with nothing sent yet the finish sends every call, else its closer does.
    /// Upstream: `giveUp` (tool_stream.zig:400).
    fn give_up(&mut self) -> bool {
        if !self.dsml_seen && !self.streamed {
            self.state = State::Abort;
            return false;
        }
        self.state = State::Buffered;
        self.json_closer = Closer {
            at: self.buffered_start + OPENER.len(),
            ..Closer::default()
        };
        true
    }

    /// One GLM state-machine step: whether `feed` goes on with the state the step left.
    /// Upstream: `glmStep` (tool_stream.zig:409).
    fn glm_step(&mut self, text: &str, out: &mut Vec<Value>) -> bool {
        if !self.cutting && tool_glm_stream::candidate(&self.glm, text) {
            let Some(end) = tool_glm_stream::complete(&mut self.glm, text) else {
                return false;
            };
            let parsed = crate::tool_parse::parse(
                &text[self.buffered_start..end],
                &self.tools,
                None,
            );
            if let Some(calls) = &parsed.calls {
                let before = out.len();
                let index = self.index;
                let streamed = self.streamed;
                if tool_glm_stream::feed(self, &text[..end], out) != tool_glm_stream::Next::Outside {
                    out.truncate(before);
                    self.index = index;
                    self.streamed = streamed;
                    self.buffered_close = CLOSER.to_string();
                    self.dsml_searched = self.pos;
                    return self.give_up();
                }
                if !same_arguments(calls, &out[before..]) {
                    out.truncate(before);
                    self.index = index;
                    self.streamed = streamed;
                    self.deferred = true;
                    self.state = State::Abort;
                    return false;
                }
            }
            self.pos = end;
            self.searched = end;
            self.state = State::Outside;
            return true;
        }
        match tool_glm_stream::feed(self, text, out) {
            tool_glm_stream::Next::Wait => false,
            tool_glm_stream::Next::Outside => true,
            tool_glm_stream::Next::Unstreamable => {
                self.buffered_close = CLOSER.to_string();
                self.dsml_searched = self.pos;
                self.give_up()
            }
            tool_glm_stream::Next::More => unreachable!(),
        }
    }

    /// Whether a call the reply's end left open had its name streamed.
    /// Upstream: `open` (tool_stream.zig:393).
    pub fn open(&self) -> bool {
        if self.state == State::Dsml {
            return self.dsml.sent > 0;
        }
        self.index >= 0
            && matches!(
                self.state,
                State::Glm | State::Function | State::Value | State::Closing
            )
    }

    /// One DSML state-machine step: whether `feed` goes on; a block it
    /// cannot stream parses whole at its closer.
    /// Upstream: `dsmlStep` (tool_stream.zig:473).
    fn dsml_step(&mut self, text: &str, out: &mut Vec<Value>) -> bool {
        match tool_dsml_stream::feed(self, text, out) {
            tool_dsml_stream::Next::Wait => false,
            tool_dsml_stream::Next::Outside => true,
            tool_dsml_stream::Next::Invalid => {
                out.truncate(self.dsml.output_start);
                self.index = self.dsml.index_start;
                self.streamed = self.dsml.streamed_start;
                self.state = State::Abort;
                false
            }
            tool_dsml_stream::Next::Rejected => {
                self.dsml_start = Some(self.dsml.start);
                self.dsml_close = self.dsml.sp.close;
                self.pos = self.dsml.start + self.dsml.sp.open.len();
                self.dsml_searched = self.pos;
                self.state = State::Outside;
                true
            }
            tool_dsml_stream::Next::More => unreachable!(),
        }
    }

    /// `feed` at the reply's end. Upstream: `finish` (tool_stream.zig:497).
    pub fn finish(&mut self, text: &str, out: &mut Vec<Value>) {
        self.finished = true;
        if self.deferred {
            self.deferred_calls(text, out, false);
            return;
        }
        self.feed(text, out);
    }

    /// `feed` of the reply's final text; a value it cuts sends the bytes held back for a closer that never came.
    /// Upstream: `finishCut` (tool_stream.zig:503).
    pub fn finish_cut(&mut self, text: &str, out: &mut Vec<Value>) {
        self.cutting = true;
        if self.deferred {
            self.deferred_calls(text, out, true);
            return;
        }
        self.finish(text, out);
        if matches!(self.state, State::Buffered | State::Call) {
            let calls = crate::tool_glm_cut::cut_calls(text, &self.tools)
                .or_else(|| crate::tool_json_cut::cut_calls(text, &self.tools));
            let Some(calls) = calls else { return };
            let sent = (self.index + 1).max(0) as usize;
            if calls.len() > sent {
                self.emit_calls(&calls[sent..], out);
            }
            return;
        }
        if self.state == State::Glm {
            tool_glm_stream::cut(self, text, out);
            return;
        }
        if self.state == State::Dsml {
            tool_dsml_stream::cut(self, text, out);
            return;
        }
        if self.state != State::Value {
            return;
        }
        let mut cut = format!(
            "{}{}{}",
            if self.typed { self.buffer.as_str() } else { "" },
            self.held,
            &text[self.pos.min(text.len())..]
        );
        if self.lead && cut.starts_with('\n') {
            cut = cut[1..].to_string();
        }
        self.lead = false;
        self.pos = text.len();
        self.held.clear();
        self.buffer.clear();
        if !cut.is_empty() {
            let fragment = if self.typed { cut } else { esc(&cut) };
            out.push(self.args(&fragment));
        }
    }

    /// Only calls not already committed: the unchanged whole-reply cut policy wins when the token cap ends it.
    /// Upstream: `deferredCalls` (tool_stream.zig:455).
    fn deferred_calls(&mut self, text: &str, out: &mut Vec<Value>, cut: bool) {
        let parsed = crate::tool_parse::parse(text, &self.tools, None);
        let calls = if cut {
            cut_calls(text, &self.tools).or(parsed.calls)
        } else {
            parsed.calls
        };
        let sent = (self.index + 1).max(0) as usize;
        if let Some(calls) = calls {
            if calls.len() > sent {
                self.emit_calls(&calls[sent..], out);
            }
        }
        self.deferred = false;
        self.pos = text.len();
        self.searched = text.len();
        self.state = State::Outside;
    }

    /// Emits whole calls as opening and argument deltas. Upstream: `emitCalls` (tool_stream.zig:128).
    fn emit_calls(&mut self, calls: &[Value], out: &mut Vec<Value>) {
        for mut delta in crate::tool_parse::deltas(calls) {
            if let Some(one) = delta
                .get_mut("tool_calls")
                .and_then(Value::as_array_mut)
                .and_then(|a| a.first_mut())
            {
                if let Some(index) = one.get("index").and_then(Value::as_i64) {
                    if let Some(obj) = one.as_object_mut() {
                        obj.insert(
                            "index".into(),
                            json!(index + self.index + 1),
                        );
                    }
                }
            }
            out.push(delta);
        }
        self.index += calls.len() as i64;
        self.streamed = true;
    }

    /// `{"tool_calls": [{"index", "function": {"arguments"}}]}`: one
    /// argument fragment. Upstream: `args` (tool_stream.zig:56).
    pub(crate) fn args(&self, fragment: &str) -> Value {
        wrap_calls(json!({
            "index": self.index,
            "function": {"arguments": fragment},
        }))
    }
}

/// Repeated keys or repaired spellings can serialize differently; they wait for the final reply policy.
/// Upstream: `sameArguments` (tool_stream.zig:445).
fn same_arguments(calls: &[Value], deltas: &[Value]) -> bool {
    if calls.len() != 1 {
        return false;
    }
    let mut arguments = String::new();
    for d in deltas {
        for one in d["tool_calls"].as_array().into_iter().flatten() {
            arguments.push_str(one["function"]["arguments"].as_str().unwrap_or(""));
        }
    }
    arguments == calls[0]["function"]["arguments"].as_str().unwrap_or("")
}

/// `reply_text.cutProse` that keeps a closed envelope the tools reject, as finished prose does.
/// Upstream: `cutProse` (tool_stream.zig:558).
pub fn cut_prose(content: &str, tools: &[Value]) -> String {
    let Some(start) = tool_parse::open_call(content) else {
        return crate::reply_text::cut_prose(content);
    };
    let kept = py_strip(
        &tool_parse::parse_envelopes(&content[..start], tools, None).content,
    )
    .to_string();
    if kept.is_empty() {
        return String::new();
    }
    let body = &content[..start];
    let lead = body.len() - py_lstrip(body).len();
    format!("{}{}", &content[..lead], kept)
}

/// Streamed reply final prose: schema-aware `cutProse` for a cut call, else `finishedProse`.
/// Upstream: `endProse` (tool_stream.zig:569).
pub fn end_prose(
    content: &str,
    text: &str,
    tools: &[Value],
    reason: &str,
    single: bool,
) -> String {
    if single {
        return py_rstrip(&crate::reply_text::finished_prose(content)).to_string();
    }
    let cut = reason == "length" && cut_calls(text, tools).is_some();
    if cut {
        cut_prose(content, tools)
    } else {
        crate::reply_text::finished_prose(content)
    }
}

/// A reply max_tokens cut inside a call: the calls its stream sent, the cut one included; None when none was left open.
/// Upstream: `cutCalls` (tool_stream.zig:580).
pub fn cut_calls(text: &str, tools: &[Value]) -> Option<Vec<Value>> {
    let mut s = Streamer::new(tools);
    let mut deltas = Vec::new();
    s.finish_cut(text, &mut deltas);
    // GLM and JSON envelopes stream no call before they close
    if !s.open() {
        return crate::tool_glm_cut::cut_calls(text, tools)
            .or_else(|| crate::tool_json_cut::cut_calls(text, tools));
    }
    #[derive(Default)]
    struct Built {
        id: String,
        name: String,
        args: String,
    }
    let mut built: Vec<Built> = (0..=(s.index + 1).max(0) as usize)
        .map(|_| Built::default())
        .collect();
    for d in &deltas {
        for one in d["tool_calls"].as_array().into_iter().flatten() {
            let Some(idx) = one["index"].as_i64() else { continue };
            if idx < 0 || idx as usize >= built.len() {
                continue;
            }
            let c = &mut built[idx as usize];
            if let Some(id) = one.get("id").and_then(Value::as_str) {
                c.id = id.to_string();
            }
            if let Some(f) = one.get("function") {
                if let Some(n) = f.get("name").and_then(Value::as_str) {
                    c.name = n.to_string();
                }
                if let Some(piece) = f.get("arguments").and_then(Value::as_str) {
                    c.args.push_str(piece);
                }
            }
        }
    }
    Some(
        built
            .into_iter()
            .map(|c| {
                json!({
                    "id": if c.id.is_empty() { crate::ids::make("call_", 24) } else { c.id },
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.args},
                })
            })
            .collect(),
    )
}

/// The JSON string quoting without its outer quotes. Upstream: `esc`
/// (tool_stream.zig:64).
fn esc(text: &str) -> String {
    let quoted = serde_json::to_string(text).unwrap_or_default();
    if quoted.len() >= 2 {
        quoted[1..quoted.len() - 1].to_string()
    } else {
        quoted
    }
}

/// Python's identifier shape, widened: letters, digits, `.`, `-` and any
/// non-ASCII. Upstream: `nameLike` (tool_stream.zig:200).
pub fn name_like(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || !(b[0].is_ascii_alphabetic() || b[0] == b'_') {
        return false;
    }
    b[1..]
        .iter()
        .all(|&ch| ch.is_ascii_alphanumeric() || matches!(ch, b'_' | b'.' | b'-') || ch >= 0x80)
}

/// `(?:NAME:)?tool_call`, any case. Upstream: `callTag` (tool_stream.zig:272).
pub fn call_tag(name: &str) -> bool {
    if name.eq_ignore_ascii_case("tool_call") {
        return true;
    }
    let Some(colon) = name.find(':') else { return false };
    name_like(&name[..colon]) && name[colon + 1..].eq_ignore_ascii_case("tool_call")
}

/// Hides tool envelopes from streamed prose, holding only a partial tag or
/// open code span between deltas. Upstream: `TextFilter` (tool_policy.zig:25).
#[derive(Clone, Default)]
pub struct TextFilter {
    buf: String,
    sent: usize,
    scan: usize,
    hidden: Option<(usize, usize)>,
    hidden_from: usize,
    deferred: bool,
    code: crate::reply_code::Scanner,
}

impl TextFilter {
    /// Upstream: `feed` (tool_policy.zig:35).
    pub fn feed(&mut self, text: &str) -> String {
        if self.deferred {
            return String::new();
        }
        self.buf.push_str(text);
        self.step(false)
    }

    /// Upstream: `finish` (tool_policy.zig:41).
    pub fn finish(&mut self) -> String {
        let tail = if self.hidden.is_some() || self.deferred {
            String::new()
        } else {
            self.step(true)
        };
        self.buf.clear();
        tail
    }

    fn step(&mut self, finished: bool) -> String {
        let emit_start = self.sent;
        if let Some(tag) = self.hidden {
            self.match_closer(tag);
            return self.buf[emit_start..self.sent].to_string();
        }
        while let Some(start) = self.buf[self.scan..].find('<').map(|i| i + self.scan) {
            let b = self.buf.as_bytes().to_vec();
            match crate::reply_code::Scanner::check(&mut self.code, &b, start, finished) {
                crate::reply_code::Status::Skip(to) => {
                    self.sent = to.min(self.buf.len());
                    self.scan = self.sent;
                    continue;
                }
                crate::reply_code::Status::Pending => {
                    self.sent = start;
                    self.scan = start;
                    return self.buf[emit_start..self.sent].to_string();
                }
                crate::reply_code::Status::Outside => {}
            }
            let rest = &self.buf[start..];
            let Some(end) = rest.find('>') else {
                if !finished {
                    let name = &rest[1..];
                    let colon = name.find(':');
                    let possible = name.is_empty()
                        || name_like(name)
                        || (colon.is_some_and(|c| {
                            name_like(&name[..c])
                                && "tool_call".starts_with(
                                    &name[c + 1..].to_ascii_lowercase(),
                                )
                        }));
                    if possible {
                        self.sent = start;
                        self.scan = start;
                        return self.buf[emit_start..self.sent].to_string();
                    }
                }
                self.sent = start + 1;
                self.scan = start + 1;
                continue;
            };
            if call_tag(&rest[1..end]) {
                self.sent = start;
                self.hidden = Some((start + 1, start + end));
                self.hidden_from = start + end + 1;
                let tag = self.hidden.expect("set");
                self.match_closer(tag);
                return self.buf[emit_start..self.sent].to_string();
            }
            self.sent = start + 1;
            self.scan = start + 1;
        }
        self.sent = self.buf.len();
        self.scan = self.buf.len();
        self.buf[emit_start..self.sent].to_string()
    }

    fn match_closer(&mut self, tag: (usize, usize)) {
        let Some(name) = self.buf.get(tag.0..tag.1).map(str::to_string) else {
            return;
        };
        let mut at = self.hidden_from;
        while let Some(i) = self.buf[at..].find('<').map(|x| x + at) {
            let bytes = self.buf.as_bytes();
            if i + 3 + name.len() > bytes.len() {
                self.hidden_from = i;
                return;
            }
            if bytes[i + 1] == b'/'
                && bytes[i + 2..i + 2 + name.len()].eq_ignore_ascii_case(name.as_bytes())
                && bytes[i + 2 + name.len()] == b'>'
            {
                self.hidden = None;
                self.deferred = true;
                return;
            }
            at = i + 1;
        }
        self.hidden_from = self.buf.len();
    }
}


/// `parallel_tool_calls: false` keeps one call and hides call markup from
/// streamed prose. Upstream: `Policy` (tool_policy.zig:120).
#[derive(Clone)]
pub struct Policy {
    /// The one-call reply: parse takes the first call only.
    pub single: bool,
    filter: TextFilter,
}

impl Policy {
    pub fn new(single: bool) -> Policy {
        Policy {
            single,
            filter: TextFilter::default(),
        }
    }

    /// Upstream: `maxCalls` (tool_policy.zig:124).
    pub fn max_calls(&self) -> Option<usize> {
        if self.single {
            Some(1)
        } else {
            None
        }
    }

    /// Filters a str delta's text (dict deltas lose tool_calls and filter
    /// content), or passes it through. Upstream: `text`
    /// (tool_policy.zig:128).
    pub fn text(&mut self, s: &str) -> String {
        if self.single {
            self.filter.feed(s)
        } else {
            s.to_string()
        }
    }

    /// Upstream: `flush` (tool_policy.zig:132).
    pub fn flush(&mut self) -> String {
        if self.single {
            self.filter.finish()
        } else {
            String::new()
        }
    }

    /// A whole string through the fresh filter. Upstream: `content`
    /// (tool_policy.zig:136).
    pub fn content(&self, s: &str) -> String {
        if !self.single {
            return s.to_string();
        }
        let mut f = TextFilter::default();
        let head = f.feed(s);
        let tail = f.finish();
        format!("{head}{tail}")
    }

    /// `parsed_content`: parsed reply content; whole envelopes left as text
    /// kept, rest filtered; unclosed stays hidden. Upstream: `parsedContent`
    /// (tool_policy.zig:142).
    pub fn parsed_content(&self, s: &str) -> String {
        if !self.single {
            return s.to_string();
        }
        let mut out = String::new();
        let mut cursor: usize = 0;
        let mut code = crate::reply_code::Scanner::default();
        while let Some((start, end)) = whole_envelope(s, cursor, &mut code) {
            out.push_str(&self.content(&s[cursor..start]));
            out.push_str(&s[start..end]);
            cursor = end;
        }
        out.push_str(&self.content(&s[cursor..]));
        out
    }

    /// Held-back malformed or unoffered call envelopes kept as reply text:
    /// `final` past the prose `sent`. Upstream: `kept` (tool_policy.zig:154).
    pub fn kept<'a>(&self, final_text: &'a str, sent: &str) -> Option<&'a str> {
        // Replies without parsed calls retain their leading whitespace; parsed content may be stripped.
        let shown = if final_text.starts_with(sent) {
            sent
        } else {
            py_lstrip(sent)
        };
        if !final_text.starts_with(shown) {
            return None;
        }
        let rest = &final_text[shown.len()..];
        if self.single {
            return if rest.is_empty() { None } else { Some(rest) };
        }
        if py_strip(rest).is_empty() {
            None
        } else {
            Some(rest)
        }
    }
}

/// The first whole envelope from `from` (`<((?:NAME:)?tool_call)>.*?</\1>`,
/// any case). Upstream: `wholeEnvelope` (tool_policy.zig:165).
fn whole_envelope(
    s: &str,
    from: usize,
    code: &mut crate::reply_code::Scanner,
) -> Option<(usize, usize)> {
    let mut at = from;
    while let Some(start) = s[at..].find('<').map(|i| i + at) {
        if let crate::reply_code::Status::Skip(to) =
            code.check(s.as_bytes(), start, true)
        {
            at = to;
            continue;
        }
        at = start + 1;
        let close = s[start..].find('>').map(|x| x + start)?;
        if !call_tag(&s[start + 1..close]) {
            continue;
        }
        let closer = format!("</{}>", &s[start + 1..close]);
        let Some(end) = find_ci_from(s, &closer, close + 1) else {
            continue;
        };
        code.jump_to(end + closer.len());
        return Some((start, end + closer.len()));
    }
    None
}

/// Upstream: `findCI` (tool_parse.zig:30) - ASCII case-insensitive, from a
/// position.
fn find_ci_from(hay: &str, needle: &str, from: usize) -> Option<usize> {
    if from > hay.len() {
        return None;
    }
    hay[from..]
        .to_ascii_lowercase()
        .find(&needle.to_ascii_lowercase())
        .map(|at| at + from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_parse::close_call;

    fn lookup_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {"name": "lookup", "parameters": {"properties": {"n": {"type": "integer"}}}},
        })]
    }

    /// The deltas one streamer sends while the reply grows through `texts`.
    /// Upstream: `streamed` (tool_stream.zig:390).
    fn streamed(tools: &[Value], texts: &[&str]) -> Vec<Value> {
        let mut s = Streamer::new(tools);
        let mut out = Vec::new();
        for t in texts {
            s.feed(t, &mut out);
        }
        out
    }

    /// The arguments a client joins from streamed deltas. Upstream:
    /// `sentArguments` (tool_stream.zig:398).
    fn sent_arguments(deltas: &[Value]) -> String {
        let mut out = String::new();
        for d in deltas {
            for one in d["tool_calls"].as_array().into_iter().flatten() {
                out.push_str(one["function"]["arguments"].as_str().unwrap_or(""));
            }
        }
        out
    }

    /// Upstream: the test at tool_stream.zig:339, assertion for assertion -
    /// the call its end token left open completes as its closing markup
    /// completes it.
    #[test]
    fn a_streamed_call_its_end_token_left_open_completes_as_its_closing_markup_completes_it() {
        let tools = lookup_tools();
        let open = format!(
            "{OPENER}\n<function=lookup>\n<parameter=q>\nfast cars\n</parameter>\n<parameter=n>\n5\n</parameter>\n"
        );
        let sent = sent_arguments(&streamed(&tools, &[&open]));
        let close = close_call(&open, &tools);
        let ended = streamed(&tools, &[&open, &format!("{open}{close}")]);
        let marked = streamed(
            &tools,
            &[&open, &format!("{open}</function>\n{CLOSER}")],
        );
        // the arguments sent before the end, closed by closedJson, are the
        // ones the client ends with
        let closed = tool_params::closed_json(&sent).expect("closable");
        assert_eq!(closed, sent_arguments(&ended));
        // and the deltas match, the heads (index 0) apart - their ids are
        // random
        assert_eq!(marked.len(), ended.len());
        for (x, y) in marked[1..].iter().zip(&ended[1..]) {
            assert_eq!(serde_json::to_string(x).unwrap(), serde_json::to_string(y).unwrap());
        }
    }

    /// Upstream: the test at tool_stream.zig:354 - a streamed call cut
    /// inside a value stays open; what it sent does not close.
    #[test]
    fn a_streamed_call_cut_inside_a_value_stays_open() {
        let tools = vec![json!({"type": "function", "function": {"name": "lookup"}})];
        let open = format!(
            "{OPENER}\n<function=lookup>\n<parameter=q>\nfast cars and more"
        );
        assert_eq!(close_call(&open, &tools), "");
        // its opening delta went out and cannot be taken back
        let sent = sent_arguments(&streamed(&tools, &[&open]));
        assert_eq!(sent, r#"{"q":"fast c"#);
        assert!(tool_params::closed_json(&sent).is_none());
    }

    /// Upstream: the test at tool_stream.zig:367 - a one-call reply drops
    /// an unoffered call and still hides an unclosed one.
    #[test]
    fn a_one_call_reply_drops_an_unoffered_call_and_still_hides_an_unclosed_one() {
        let tools = vec![json!({"type": "function", "function": {"name": "lookup"}})];
        let single = Policy::new(true);
        let text = format!(
            "Launching. {OPENER}<function=launch><parameter=when>now</function>{CLOSER}"
        );
        // what attachCalls makes of the reply: the parse, then the policy's
        // content
        let r = crate::tool_parse::parse(&text, &tools, single.max_calls());
        assert!(r.calls.is_none());
        // an unoffered envelope is retained as content even for a one-call reply
        assert_eq!(r.content, text);
        assert_eq!(r.rejected_envelopes, 1);
        assert_eq!(single.parsed_content(&r.content), text);
        assert_eq!(
            single.parsed_content(&format!("Launching. {OPENER}{{\"name\"")),
            "Launching. "
        );
        // a stream that sent the prose before the block ends with the block
        let kept = single.kept(&text, "\nLaunching. ").unwrap();
        assert_eq!(kept, &text["Launching. ".len()..]);
        assert!(single.kept("Launching.", "Launching. ").is_none());
        let parallel = Policy::new(false);
        assert_eq!(
            parallel.kept(&text, "Launching. "),
            Some(&text["Launching. ".len()..])
        );
    }

    #[test]
    fn the_filter_hides_the_markup_and_holds_a_partial_tag() {
        let mut f = TextFilter::default();
        // A whole envelope hides; later prose waits for the final parse
        assert_eq!(f.feed(&format!("a {OPENER}call text{CLOSER} b")), "a ");
        assert_eq!(f.feed(" tail"), "");
        // A partial opener stays pending until it cannot be one
        let mut f = TextFilter::default();
        assert_eq!(f.feed("x <to"), "x ");
        assert_eq!(f.feed("ol_call> y"), "");
        assert_eq!(f.finish(), "");
        // A tag that cannot be a call passes through
        let mut f = TextFilter::default();
        assert_eq!(f.feed("a <b> c"), "a <b> c");
        assert_eq!(f.finish(), "");
        let single = Policy::new(true);
        assert_eq!(single.max_calls(), Some(1));
    }
    /// Upstream: `tool_stream_test.zig:322` — DSML containment survives every
    /// byte boundary and preserves adjacent call order.
    #[test]
    fn dsml_containment_survives_every_byte_boundary_and_preserves_adjacent_call_order() {
        let legacy = "<tool_call><function=lookup></function></tool_call>";
        let dsml = [
            (
                "<\u{ff5c}DSML\u{ff5c}tool_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\"><\u{ff5c}DSML\u{ff5c}parameter name=\"q\" string=\"true\">",
                "</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke></\u{ff5c}DSML\u{ff5c}tool_calls>",
            ),
            (
                "<\u{ff5c}DSML\u{ff5c} calls><\u{ff5c}DSML\u{ff5c} invoke name=\"lookup\"><\u{ff5c}DSML\u{ff5c} parameter name=\"q\" string=\"true\">",
                "</\u{ff5c}DSML\u{ff5c} parameter></\u{ff5c}DSML\u{ff5c} invoke></\u{ff5c}DSML\u{ff5c} calls>",
            ),
        ];
        for (prefix, suffix) in dsml {
            for literal in [legacy, "<tool_call><function=lookup></function>"] {
                let text = format!("{legacy}{prefix}{literal}{suffix}{legacy}");
                let expected = format!(
                    "{{}}{{\"q\":{}}}{{}}",
                    serde_json::to_string(literal).unwrap()
                );
                let char_bounds: Vec<usize> = {
                    let mut v: Vec<usize> = text
                        .char_indices()
                        .map(|(i, c)| i + c.len_utf8())
                        .collect();
                    v.insert(0, 0);
                    v
                };
                for boundary in char_bounds {
                    let tools = lookup_tools();
                    let mut s = Streamer::new(&tools);
                    let mut out = Vec::new();
                    let feed_full = |s: &mut Streamer, out: &mut Vec<Value>| {
                        s.feed(&text, out);
                    };
                    s.feed(&text[..boundary], &mut out);
                    feed_full(&mut s, &mut out);
                    s.feed(&text, &mut out);
                    let mut calls: i64 = 0;
                    for delta in &out {
                        for call in delta["tool_calls"].as_array().into_iter().flatten() {
                            if call.get("id").is_none() {
                                continue;
                            }
                            assert_eq!(calls, call["index"].as_i64().unwrap());
                            assert_eq!(call["function"]["name"], "lookup");
                            calls += 1;
                        }
                    }
                    assert_eq!(calls, 3, "{boundary} {text}");
                    assert_eq!(sent_arguments(&out), expected, "{boundary} {text}");
                }
            }
        }
    }

    /// Upstream: `tool_stream_test.zig:357` — an unfinished DSML block streams
    /// the call it began, its nested XML as argument text.
    #[test]
    fn an_unfinished_dsml_block_streams_the_call_it_began_its_nested_xml_as_argument_text() {
        let dsml = [
            (
                "<\u{ff5c}DSML\u{ff5c}tool_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\"><\u{ff5c}DSML\u{ff5c}parameter name=\"q\" string=\"true\">",
                "</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke></\u{ff5c}DSML\u{ff5c}tool_calls>",
            ),
            (
                "<\u{ff5c}DSML\u{ff5c} calls><\u{ff5c}DSML\u{ff5c} invoke name=\"lookup\"><\u{ff5c}DSML\u{ff5c} parameter name=\"q\" string=\"true\">",
                "</\u{ff5c}DSML\u{ff5c} parameter></\u{ff5c}DSML\u{ff5c} invoke></\u{ff5c}DSML\u{ff5c} calls>",
            ),
        ];
        let literals = [
            (
                "<tool_call><function=lookup></function></tool_call>",
                "{\"q\":\"<tool_call><function=lookup></function></tool_call>",
            ),
            (
                "<tool_call><function=lookup></function>",
                "{\"q\":\"<tool_call><function=lookup></function>",
            ),
            (
                "<tool_call>{\"name\":\"lookup\",\"arguments\":{}",
                "{\"q\":\"<tool_call>{\\\"name\\\":\\\"lookup\\\",\\\"arguments\\\":{}",
            ),
        ];
        for (prefix, _suffix) in dsml {
            for (literal, want_args) in literals {
                let tools = lookup_tools();
                let text = format!("{prefix}{literal}");
                let name_end = text.find("\">").unwrap() + 2;
                let mut s = Streamer::new(&tools);
                let mut out = Vec::new();
                let mut last = 0usize;
                for idx in 0..=text.len() {
                    if !text.is_char_boundary(idx) {
                        continue;
                    }
                    s.feed(&text[..idx], &mut out);
                    if idx <= name_end {
                        assert_eq!(out.len(), usize::from(idx == name_end), "{idx}");
                    }
                    assert!(out.len() >= last);
                    last = out.len();
                }
                let tail = crate::tool_parse::close_call(&text, &tools);
                assert_eq!(tail, "");
                s.feed(&format!("{text}{tail}"), &mut out);
                assert_eq!(last, out.len());
                let mut headers = 0usize;
                for delta in &out {
                    for call in delta["tool_calls"].as_array().into_iter().flatten() {
                        if call.get("id").is_none() {
                            continue;
                        }
                        assert_eq!(headers as i64, call["index"].as_i64().unwrap());
                        assert_eq!(call["function"]["name"], "lookup");
                        headers += 1;
                    }
                }
                assert_eq!(headers, 1);
                assert_eq!(sent_arguments(&out), want_args);
                assert!(s.streamed());
            }
        }
    }

    /// Upstream: `tool_stream_test.zig:410` — a malformed DSML block's header
    /// stands: its nested XML is argument text and the next call arrives.
    #[test]
    fn a_malformed_dsml_blocks_header_stands_its_nested_xml_is_argument_text_and_the_next_call_arrives() {
        let legacy = "<tool_call><function=lookup></function></tool_call>";
        let prefixes = [
            (
                "<\u{ff5c}DSML\u{ff5c}tool_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\"><\u{ff5c}DSML\u{ff5c}parameter name=\"q\" string=\"true\">",
                "</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}tool_calls>",
            ),
            (
                "<\u{ff5c}DSML\u{ff5c} calls><\u{ff5c}DSML\u{ff5c} invoke name=\"lookup\"><\u{ff5c}DSML\u{ff5c} parameter name=\"q\" string=\"true\">",
                "</\u{ff5c}DSML\u{ff5c} parameter></\u{ff5c}DSML\u{ff5c} calls>",
            ),
        ];
        for (prefix, suffix) in prefixes {
            let malformed = format!("{prefix}{legacy}{suffix}");
            let text = format!("{malformed}{legacy}");
            let tools = lookup_tools();
            let mut s = Streamer::new(&tools);
            let mut out = Vec::new();
            let name_end = text.find("\">").unwrap() + 2;
            let mut last = 0usize;
            for idx in 0..=text.len() {
                if !text.is_char_boundary(idx) {
                    continue;
                }
                s.feed(&text[..idx], &mut out);
                if idx <= name_end {
                    assert_eq!(out.len(), usize::from(idx == name_end), "{idx}");
                }
                assert!(out.len() >= last);
                last = out.len();
            }
            let mut calls = 0usize;
            for delta in &out {
                for call in delta["tool_calls"].as_array().into_iter().flatten() {
                    calls += usize::from(call.get("id").is_some());
                }
            }
            assert_eq!(calls, 2);
            assert_eq!(
                sent_arguments(&out),
                "{\"q\":\"<tool_call><function=lookup></function></tool_call>\"{}"
            );
        }
    }


    /// The arguments the stream gives the client for one case.
    /// Upstream: `streamedArguments` (tool_stream_test.zig:105).
    fn witness_streamed_arguments(c: crate::tool_union_witness::Case) -> String {
        let tools = crate::tool_union_witness::tools_with(c.schema, c.defs);
        let reply = crate::tool_union_witness::reply(c.value);
        sent_arguments(&streamed(&tools, &[&reply]))
    }

    /// The arguments as one canonical JSON text. Upstream: `canonical`
    /// (tool_stream_test.zig:112).
    fn witness_canonical(text: &str) -> String {
        let v: Value = serde_json::from_str(text).expect("canonical JSON");
        serde_json::to_string(&v).unwrap()
    }

    fn assert_witness_suite(suite: &[crate::tool_union_witness::Case]) {
        for c in suite {
            assert_eq!(
                witness_canonical(c.expected),
                witness_canonical(&witness_streamed_arguments(*c)),
                "case value {:?}",
                c.value
            );
        }
    }

    /// Upstream: `tool_stream_test.zig:39  test "a streamed parameter whose schema is a union comes back as the value the model wrote"`.
    #[test]
    fn a_streamed_parameter_whose_schema_is_a_union_comes_back_as_the_value_the_model_wrote() {
        assert_witness_suite(&crate::tool_union_witness::CASES);
    }

    /// Upstream: `tool_stream_test.zig:46  test "a streamed quoted string under a union stays the text the model wrote"`.
    #[test]
    fn a_streamed_quoted_string_under_a_union_stays_the_text_the_model_wrote() {
        assert_witness_suite(&crate::tool_union_witness::QUOTED_CASES);
    }

    /// Upstream: `tool_stream_test.zig:53  test "a streamed parameter whose schema points at a definition comes back as the value the model wrote"`.
    #[test]
    fn a_streamed_parameter_whose_schema_points_at_a_definition_comes_back_as_the_value_the_model_wrote() {
        assert_witness_suite(&crate::tool_union_witness::REF_CASES);
    }

    /// Upstream: `tool_stream_test.zig:60  test "a streamed parameter whose schema combines branches comes back as the value the model wrote"`.
    #[test]
    fn a_streamed_parameter_whose_schema_combines_branches_comes_back_as_the_value_the_model_wrote() {
        assert_witness_suite(&crate::tool_union_witness::COMBINED_CASES);
    }

    /// Upstream: `tool_stream_test.zig:67  test "a streamed parameter whose schema names a number and an integer takes the integer"`.
    #[test]
    fn a_streamed_parameter_whose_schema_names_a_number_and_an_integer_takes_the_integer() {
        assert_witness_suite(&crate::tool_union_witness::NUMBER_CASES);
    }

    /// Upstream: `tool_stream_test.zig:74  test "a streamed parameter whose schema constrains the value with every keyword comes back as the value the model wrote"`.
    #[test]
    fn a_streamed_parameter_whose_schema_constrains_the_value_with_every_keyword_comes_back_as_the_value_the_model_wrote() {
        assert_witness_suite(&crate::tool_union_witness::KEYWORD_CASES);
    }

    /// Upstream: `tool_stream_test.zig:81  test "a streamed parameter whose schema points at a definition by pointer comes back as the value the model wrote"`.
    #[test]
    fn a_streamed_parameter_whose_schema_points_at_a_definition_by_pointer_comes_back_as_the_value_the_model_wrote() {
        assert_witness_suite(&crate::tool_union_witness::POINTER_CASES);
    }

    /// Upstream: `tool_stream_test.zig:88  test "a streamed parameter whose schema names no kinds constrains nothing"`.
    #[test]
    fn a_streamed_parameter_whose_schema_names_no_kinds_constrains_nothing() {
        assert_witness_suite(&crate::tool_union_witness::UNCONSTRAINED_CASES);
    }
}
