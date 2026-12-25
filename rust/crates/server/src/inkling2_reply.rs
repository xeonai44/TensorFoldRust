//! Inkling 2's full native reply, split by control-token identity rather than text.
//!
//! Port of `zig/src/server/inkling2_reply.zig` (370 lines). Results and
//! streamed state own their strings; the model text operations mirror
//! `model_text.Text`'s vtable subset the parser reads.

use crate::native_reply::Result as NativeResult;
use crate::tool_specs::tool_name;
use serde_json::{Map, Value};
use tensorfold_core::tokenizer::unicode;

/// The model text operations the reply parser reads.
///
/// Upstream: `model_text.Text`'s `token_id`, `token_string`, `added`,
/// `special`, `token_bytes` and `decode`.
pub trait ModelText {
    fn token_id(&self, spelling: &str) -> Option<u32>;
    fn token_string(&self, id: u32) -> Option<String>;
    fn is_added(&self, id: u32) -> bool;
    fn is_special(&self, id: u32) -> bool;
    /// Token-local exact bytes, or `None` for a context-dependent tokenizer.
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>>;
    /// Decode ids without special-token stripping.
    fn decode(&self, ids: &[u32]) -> Vec<u8>;
}

impl ModelText for tensorfold_core::Tokenizer {
    fn token_id(&self, spelling: &str) -> Option<u32> {
        self.special_token_id(spelling)
    }
    fn token_string(&self, id: u32) -> Option<String> {
        tensorfold_core::Tokenizer::token_string(self, id)
    }
    fn is_added(&self, id: u32) -> bool {
        tensorfold_core::Tokenizer::is_added(self, id)
    }
    fn is_special(&self, id: u32) -> bool {
        tensorfold_core::Tokenizer::is_special(self, id)
    }
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        tensorfold_core::Tokenizer::token_bytes(self, id)
    }
    fn decode(&self, ids: &[u32]) -> Vec<u8> {
        tensorfold_core::Tokenizer::decode(self, ids).into_bytes()
    }
}

impl ModelText for crate::state::Text {
    fn token_id(&self, spelling: &str) -> Option<u32> {
        self.tokenizer.special_token_id(spelling)
    }
    fn token_string(&self, id: u32) -> Option<String> {
        self.tokenizer.token_string(id)
    }
    fn is_added(&self, id: u32) -> bool {
        self.tokenizer.is_added(id)
    }
    fn is_special(&self, id: u32) -> bool {
        self.tokenizer.is_special(id)
    }
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.tokenizer.token_bytes(id)
    }
    fn decode(&self, ids: &[u32]) -> Vec<u8> {
        self.tokenizer.decode(ids).into_bytes()
    }
}

/// Upstream: `inkling2_reply.zig:11  const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    MessageModel,
    MessageOther,
    Thinking,
    ContentText,
    InvokeToolText,
    ToolError,
    InvokeToolJson,
    EndMessage,
    EndSampling,
}

struct Control {
    kind: Kind,
    spelling: &'static str,
}

/// Upstream: `inkling2_reply.zig:24  const controls`.
const CONTROLS: [Control; 11] = [
    Control { kind: Kind::MessageModel, spelling: "<|message_model|>" },
    Control { kind: Kind::MessageOther, spelling: "<|message_user|>" },
    Control { kind: Kind::MessageOther, spelling: "<|message_system|>" },
    Control { kind: Kind::MessageOther, spelling: "<|message_tool|>" },
    Control { kind: Kind::Thinking, spelling: "<|content_thinking|>" },
    Control { kind: Kind::ContentText, spelling: "<|content_text|>" },
    Control { kind: Kind::InvokeToolText, spelling: "<|content_invoke_tool_text|>" },
    Control { kind: Kind::ToolError, spelling: "<|content_tool_error|>" },
    Control { kind: Kind::InvokeToolJson, spelling: "<|content_invoke_tool_json|>" },
    Control { kind: Kind::EndMessage, spelling: "<|end_message|>" },
    Control { kind: Kind::EndSampling, spelling: "<|content_model_end_sampling|>" },
];

type Resolved = [Option<u32>; CONTROLS.len()];

fn resolve<M: ModelText + ?Sized>(text: &M) -> Resolved {
    let mut out: Resolved = [None; CONTROLS.len()];
    for (control, slot) in CONTROLS.iter().zip(out.iter_mut()) {
        let Some(id) = text.token_id(control.spelling) else { continue };
        if !text.is_added(id) {
            continue;
        }
        if text.token_string(id).as_deref() == Some(control.spelling) {
            *slot = Some(id);
        }
    }
    out
}

fn control_kind<M: ModelText + ?Sized>(text: &M, ids: &Resolved, id: u32) -> Option<Kind> {
    if !text.is_added(id) {
        return None;
    }
    for (control_id, control) in ids.iter().zip(CONTROLS.iter()) {
        if *control_id == Some(id) {
            return Some(control.kind);
        }
    }
    None
}

const REPLACEMENT: &str = "\u{fffd}";

/// `b` as the tokenizer's lossy decode reads it (`unicode.scan`), each piece
/// passed to `emit` with its offset into `b`; returns the bytes used.
fn lossy(b: &[u8], done: bool, mut emit: impl FnMut(usize, &[u8])) -> usize {
    let mut i = 0usize;
    while i < b.len() {
        let step = unicode::scan(b, i);
        if step.cp.is_some() {
            emit(i, &b[i..i + step.len]);
        } else if !done && i + step.len == b.len() && (0xC2..=0xF4).contains(&b[i]) {
            break; // a character still arriving
        } else {
            emit(i, REPLACEMENT.as_bytes());
        }
        i += step.len;
    }
    i
}

/// A channel's whole UTF-8 characters, a tail waiting past dropped tokens;
/// one U+FFFD per maximal invalid subpart.
///
/// Upstream: `inkling2_reply.zig:86  const Channel`.
#[derive(Clone, Debug, Default)]
struct Channel {
    text: Vec<u8>,
    tail: Vec<u8>,
}

impl Channel {
    fn settle(&mut self, b: &[u8], done: bool) -> usize {
        let out = &mut self.text;
        lossy(b, done, |_, piece| out.extend_from_slice(piece))
    }

    fn add(&mut self, bytes: &[u8]) {
        self.tail.extend_from_slice(bytes);
        let used = self.settle(&self.tail.clone(), false);
        self.tail.drain(..used);
    }

    /// Whole characters while the reply grows; once it is done, an
    /// unfinished character reads as one replacement.
    fn view(&self, done: bool) -> String {
        if !done || self.tail.is_empty() {
            return String::from_utf8_lossy(&self.text).into_owned();
        }
        let mut out = Channel {
            text: self.text.clone(),
            tail: Vec::new(),
        };
        out.settle(&self.tail, true);
        String::from_utf8_lossy(&out.text).into_owned()
    }

    fn clear(&mut self) {
        self.text.clear();
        self.tail.clear();
    }
}

fn finish_tool(
    payload: &[u8],
    tools: &[Value],
    calls: &mut Vec<Value>,
    rejected: &mut usize,
) {
    let Ok(Value::Object(document)) = serde_json::from_slice::<Value>(payload) else {
        *rejected += 1;
        return;
    };
    let Some(Value::String(name)) = document.get("name") else {
        *rejected += 1;
        return;
    };
    let Some(Value::Object(arguments)) = document.get("args") else {
        *rejected += 1;
        return;
    };
    let offered = tools.iter().any(|tool| tool_name(tool) == name.as_str());
    if !offered {
        *rejected += 1;
        return;
    }
    let arguments = match serde_json::to_string(&Value::Object(arguments.clone())) {
        Ok(text) => text,
        Err(_) => {
            *rejected += 1;
            return;
        }
    };
    let mut function = Map::new();
    function.insert("name".into(), Value::String(name.clone()));
    function.insert("arguments".into(), Value::String(arguments));
    let mut call = Map::new();
    call.insert("id".into(), Value::String(format!("call_{}", calls.len())));
    call.insert("type".into(), Value::String("function".into()));
    call.insert("function".into(), Value::Object(function));
    calls.push(Value::Object(call));
}

/// The reply's raw text as its lossy decode reads it, controls spelled, and
/// where each piece's exact bytes begin.
///
/// Upstream: `inkling2_reply.zig:164  pub const RawText`.
#[derive(Clone, Debug, Default)]
pub struct RawText {
    pub text: Vec<u8>,
    /// Each piece's offset in `text`.
    pub dec: Vec<usize>,
    /// Each piece's exact bytes' offset in the raw bytes.
    pub src: Vec<usize>,
    pub settled: usize,
}

impl RawText {
    fn emit(&mut self, base: usize, at: usize, piece: &[u8]) {
        self.dec.push(self.text.len());
        self.src.push(base + at);
        self.text.extend_from_slice(piece);
    }

    fn add(&mut self, raw: &[u8]) {
        let base = self.settled;
        let mut pieces: Vec<(usize, Vec<u8>)> = Vec::new();
        let used = lossy(&raw[self.settled..], false, |at, piece| {
            pieces.push((at, piece.to_vec()));
        });
        for (at, piece) in pieces {
            self.emit(base, at, &piece);
        }
        self.settled += used;
    }

    /// The decoded text; once the reply is done, an unfinished character at
    /// its end reads as replacements.
    pub fn view(&self, raw: &[u8], done: bool) -> RawText {
        if !done || self.settled == raw.len() {
            return self.clone();
        }
        let mut out = RawText {
            text: self.text.clone(),
            dec: self.dec.clone(),
            src: self.src.clone(),
            settled: self.settled,
        };
        let base = self.settled;
        let mut pieces: Vec<(usize, Vec<u8>)> = Vec::new();
        let used = lossy(&raw[self.settled..], true, |at, piece| {
            pieces.push((at, piece.to_vec()));
        });
        for (at, piece) in pieces {
            out.emit(base, at, &piece);
        }
        out.settled += used;
        out
    }

    /// The exact-byte offset of decoded offset `at`, which starts a piece: a
    /// stop and its prefixes start on one.
    pub fn exact(&self, raw_len: usize, at: usize) -> usize {
        if at >= self.text.len() {
            return raw_len;
        }
        let mut lo = 0usize;
        let mut hi = self.dec.len();
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.dec[mid] <= at {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        self.src[lo]
    }

    /// The decoded text as a lossy string.
    pub fn text_str(&self) -> String {
        String::from_utf8_lossy(&self.text).into_owned()
    }
}

/// Upstream: `inkling2_reply.zig:169  const State`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum State {
    #[default]
    None,
    Thinking,
    Content,
    ToolJson,
    Foreign,
}

/// Owns the reply parser between growing token prefixes.
///
/// Upstream: `inkling2_reply.zig:199  pub const Stream`.
#[derive(Clone, Debug)]
pub struct Stream<M> {
    pub text: M,
    resolved: Resolved,
    content: Channel,
    reasoning: Channel,
    tool_payload: Channel,
    calls: Vec<Value>,
    state: State,
    /// Every id from a thinking block's header through its close.
    pub reasoning_tokens: usize,
    /// Ids of the current message header so far, which a thinking block counts as its own.
    header: usize,
    /// Message headers seen; text before the first is a bare reply, as a grammar holds one.
    messages: usize,
    /// The newest header is a user, system or tool turn.
    foreign: bool,
    /// Tool calls refused: malformed, unoffered, or left open by a new header.
    rejected: usize,
    next: usize,
    /// The reply's exact token bytes, controls spelled, kept for stop strings.
    pub raw: Vec<u8>,
    pub track_raw: bool,
    /// Every token has token-local bytes; false: the raw text cannot place a stop.
    pub raw_ok: bool,
    /// `raw` as the lossy decode reads it: stops are found there, then placed in `raw`.
    pub decoded: RawText,
}

impl<M: ModelText> Stream<M> {
    /// Upstream: `inkling2_reply.zig:225  pub fn init`.
    pub fn new(text: M) -> Stream<M> {
        let resolved = resolve(&text);
        Stream {
            text,
            resolved,
            content: Channel::default(),
            reasoning: Channel::default(),
            tool_payload: Channel::default(),
            calls: Vec::new(),
            state: State::None,
            reasoning_tokens: 0,
            header: 0,
            messages: 0,
            foreign: false,
            rejected: 0,
            next: 0,
            raw: Vec::new(),
            track_raw: false,
            raw_ok: true,
            decoded: RawText::default(),
        }
    }

    /// Upstream: `inkling2_reply.zig:229  pub fn result`.
    pub fn result(&self, finished: bool) -> NativeResult {
        let tool_open = self.state == State::ToolJson;
        NativeResult {
            content: self.content.view(finished),
            reasoning: self.reasoning.view(finished),
            calls: if self.calls.is_empty() {
                None
            } else {
                Some(self.calls.clone())
            },
            reasoning_tokens: self.reasoning_tokens,
            rejected: self.rejected > 0 || tool_open,
            rejected_calls: self.rejected + usize::from(tool_open),
            open_think: self.state == State::Thinking,
            bare: self.bare(),
            ..NativeResult::default()
        }
    }

    /// The finished reply: an unfinished character at a channel's end reads
    /// as replacements.
    pub fn done(&self) -> NativeResult {
        self.result(true)
    }

    /// No message header has arrived: the reply is bare text, as a grammar
    /// from its first token writes.
    pub fn bare(&self) -> bool {
        self.messages == 0
    }

    /// Neither a listed control nor any other special token of the
    /// tokenizer: text a block holds.
    pub fn payload(&self, id: u32) -> bool {
        control_kind(&self.text, &self.resolved, id).is_none() && !self.text.is_special(id)
    }

    fn channel(&mut self) -> Option<&mut Channel> {
        match self.state {
            State::Thinking => Some(&mut self.reasoning),
            State::Content => Some(&mut self.content),
            State::ToolJson => Some(&mut self.tool_payload),
            State::None => {
                if self.bare() {
                    Some(&mut self.content)
                } else {
                    None
                }
            }
            State::Foreign => None,
        }
    }

    /// Payload ids' bytes, token by token, so a character split around a
    /// dropped token stays whole.
    fn add(&mut self, run: &[u32]) {
        for (i, &id) in run.iter().enumerate() {
            if let Some(bytes) = self.text.token_bytes(id) {
                self.channel().unwrap().add(&bytes);
            } else {
                // a decoder whose tokens' bytes depend on their neighbours:
                // the rest of the run decodes as one
                let decoded = self.text.decode(&run[i..]);
                self.channel().unwrap().add(&decoded);
                return;
            }
        }
    }

    /// The first `len` bytes of payload token `id`, where a stop string cuts
    /// the reply inside it.
    pub fn partial(&mut self, id: u32, bytes: &[u8]) {
        if !self.payload(id) {
            return;
        }
        if let Some(ch) = self.channel() {
            ch.add(bytes);
        }
    }

    /// Append `ids`' exact bytes to the raw text; a token without token-local
    /// bytes ends it.
    fn keep_raw(&mut self, ids: &[u32]) {
        for &id in ids {
            if !self.raw_ok {
                return;
            }
            if let Some(bytes) = self.text.token_bytes(id) {
                self.raw.extend_from_slice(&bytes);
            } else {
                self.raw_ok = false;
            }
        }
        if self.raw_ok {
            self.decoded.add(&self.raw);
        }
    }

    /// Consume only the new suffix; ids is a monotonically growing full
    /// prefix, and EOS stripping must never shrink it.
    ///
    /// Upstream: `inkling2_reply.zig:290  pub fn extend`.
    pub fn extend(&mut self, ids: &[u32], tools: &[Value]) -> NativeResult {
        assert!(ids.len() >= self.next);
        let from = self.next;
        while self.next < ids.len() {
            let id = ids[self.next];
            let kind = control_kind(&self.text, &self.resolved, id);
            if matches!(kind, Some(Kind::MessageModel | Kind::MessageOther)) {
                // every role header is a hard boundary: it closes an open
                // block, and a call in it never finished
                if self.state == State::ToolJson {
                    self.rejected += 1;
                }
                self.state = State::None;
                self.messages += 1;
                self.header = 1;
                self.foreign = kind == Some(Kind::MessageOther);
                self.next += 1;
                continue;
            }
            if self.state == State::Thinking {
                self.reasoning_tokens += 1;
            }
            if kind == Some(Kind::EndSampling) {
                // closes nothing: an open channel stays reported, and with
                // ignore_eos the reply goes on
                self.next += 1;
                continue;
            }
            if kind == Some(Kind::EndMessage) {
                if self.state == State::ToolJson {
                    let payload = self.tool_payload.view(true);
                    finish_tool(
                        payload.as_bytes(),
                        tools,
                        &mut self.calls,
                        &mut self.rejected,
                    );
                }
                self.state = State::None;
                self.header = 0;
                self.next += 1;
                continue;
            }
            if self.state == State::None {
                if let Some(found) = kind {
                    self.state = if self.foreign {
                        State::Foreign
                    } else {
                        match found {
                            Kind::Thinking => State::Thinking,
                            Kind::ContentText | Kind::InvokeToolText | Kind::ToolError => {
                                State::Content
                            }
                            Kind::InvokeToolJson => State::ToolJson,
                            _ => State::None,
                        }
                    };
                    if self.state == State::Thinking {
                        self.reasoning_tokens += self.header + 1;
                    }
                    if self.state == State::ToolJson {
                        self.tool_payload.clear();
                    }
                    self.header = 0;
                    self.next += 1;
                    continue;
                }
            }
            if self.channel().is_none() {
                // a header's name, a foreign turn's text, or text between
                // blocks: never the reply's
                if self.state == State::None && self.header > 0 {
                    self.header += 1;
                }
                self.next += 1;
                continue;
            }
            if !self.payload(id) {
                // a control or any other special token inside a block is never payload
                self.next += 1;
                continue;
            }
            let start = self.next;
            self.next += 1;
            while self.next < ids.len() && self.payload(ids[self.next]) {
                self.next += 1;
            }
            if self.state == State::Thinking {
                self.reasoning_tokens += self.next - start - 1;
            }
            self.add(&ids[start..self.next]);
        }
        if self.track_raw {
            self.keep_raw(&ids[from..self.next]);
        }
        self.result(false)
    }
}

/// Parse a whole reply through the same cursor used by streamed replies.
///
/// Upstream: `inkling2_reply.zig:368  pub fn parse`.
pub fn parse<M: ModelText>(text: M, ids: &[u32], tools: &[Value]) -> NativeResult {
    let mut stream = Stream::new(text);
    let _ = stream.extend(ids, tools);
    stream.done()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Upstream: `inkling2_fake.zig`'s Piece/Fake.
    #[derive(Clone, Copy)]
    struct Piece {
        id: u32,
        text: &'static str,
        added: bool,
    }

    const fn plain(id: u32, text: &'static str) -> Piece {
        Piece { id, text, added: false }
    }

    const MESSAGE_MODEL: Piece = Piece { id: 200001, text: "<|message_model|>", added: true };
    const CONTENT_TEXT: Piece = Piece { id: 200004, text: "<|content_text|>", added: true };
    const END_SAMPLING: Piece = Piece {
        id: 200006,
        text: "<|content_model_end_sampling|>",
        added: true,
    };
    const CONTENT_THINKING: Piece = Piece {
        id: 200008,
        text: "<|content_thinking|>",
        added: true,
    };
    const END_MESSAGE: Piece = Piece { id: 200010, text: "<|end_message|>", added: true };
    const CONTENT_TOOL_ERROR: Piece = Piece {
        id: 200022,
        text: "<|content_tool_error|>",
        added: true,
    };
    const CONTENT_TOOL_JSON: Piece = Piece {
        id: 200049,
        text: "<|content_invoke_tool_json|>",
        added: true,
    };
    const CONTENT_TOOL_TEXT: Piece = Piece {
        id: 200057,
        text: "<|content_invoke_tool_text|>",
        added: true,
    };
    const MESSAGE_USER: Piece = Piece { id: 200000, text: "<|message_user|>", added: true };
    const MESSAGE_TOOL: Piece = Piece { id: 200003, text: "<|message_tool|>", added: true };
    const MESSAGE_SYSTEM: Piece = Piece {
        id: 200002,
        text: "<|message_system|>",
        added: true,
    };
    const END_OF_TEXT: Piece = Piece { id: 199999, text: "<|endoftext|>", added: true };
    const CONTENT_XML: Piece = Piece { id: 200024, text: "<|content_xml|>", added: true };
    const UNUSED: Piece = Piece { id: 200030, text: "<|unused_200030|>", added: true };

    /// Token ids the fake has decoded, summed over every call.
    static DECODED_IDS: AtomicUsize = AtomicUsize::new(0);

    struct Fake {
        pieces: Vec<Piece>,
    }

    impl Fake {
        fn new(pieces: &[Piece]) -> Fake {
            Fake {
                pieces: pieces.to_vec(),
            }
        }
        fn find(&self, id: u32) -> Option<Piece> {
            self.pieces.iter().copied().find(|p| p.id == id)
        }
    }

    impl ModelText for Fake {
        fn token_id(&self, spelling: &str) -> Option<u32> {
            self.pieces
                .iter()
                .find(|p| p.added && p.text == spelling)
                .map(|p| p.id)
        }
        fn token_string(&self, id: u32) -> Option<String> {
            Some(self.find(id).map_or_else(String::new, |p| p.text.to_string()))
        }
        fn is_added(&self, id: u32) -> bool {
            self.find(id).is_some_and(|p| p.added)
        }
        fn is_special(&self, id: u32) -> bool {
            self.is_added(id)
        }
        fn token_bytes(&self, _id: u32) -> Option<Vec<u8>> {
            None
        }
        fn decode(&self, ids: &[u32]) -> Vec<u8> {
            DECODED_IDS.fetch_add(ids.len(), Ordering::SeqCst);
            let mut out = Vec::new();
            for &id in ids {
                let piece = self.find(id).expect("unknown fake token");
                out.extend_from_slice(piece.text.as_bytes());
            }
            out
        }
    }

    fn parse_pieces(pieces: &[Piece], tools: &[Value]) -> NativeResult {
        let ids: Vec<u32> = pieces.iter().map(|p| p.id).collect();
        parse(Fake::new(pieces), &ids, tools)
    }

    fn offered_tools(names: &[&str]) -> Vec<Value> {
        names
            .iter()
            .map(|name| json!({"type": "function", "function": {"name": name}}))
            .collect()
    }

    fn expect_call(calls: Option<&Vec<Value>>, index: usize, name: &str, arguments: &str) {
        let all = calls.expect("calls");
        let call = &all[index];
        assert_eq!(call["id"], format!("call_{index}"));
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], name);
        assert_eq!(call["function"]["arguments"], arguments);
    }

    /// Mirrors `inkling2_reply_test.zig:15`.
    #[test]
    fn inkling2_parse_raw_checkpoint_sample_line_two_splits_thinking_and_answer_without_sampling_eos() {
        let pieces = [
            MESSAGE_MODEL,
            CONTENT_THINKING,
            plain(1, "The user asks: ... 340 + 51 = 391. ... "),
            END_MESSAGE,
            MESSAGE_MODEL,
            CONTENT_TEXT,
            plain(2, "391"),
            END_MESSAGE,
        ];
        let got = parse_pieces(&pieces, &[]);
        assert_eq!(got.content, "391");
        assert_eq!(got.reasoning, "The user asks: ... 340 + 51 = 391. ... ");
        assert_eq!(got.reasoning_tokens, 4);
        assert!(got.calls.is_none());
        assert!(!got.rejected);
        assert!(!got.open_think);
    }

    /// Mirrors `inkling2_reply_test.zig:39`.
    #[test]
    fn inkling2_parse_named_and_unnamed_repeated_blocks_join_exactly_without_separators_or_stripping() {
        let pieces = [
            MESSAGE_MODEL,
            plain(10, "first-name"),
            CONTENT_THINKING,
            plain(11, "  first\n"),
            END_MESSAGE,
            CONTENT_TEXT,
            plain(12, "\nalpha"),
            END_MESSAGE,
            MESSAGE_MODEL,
            plain(13, "second-name"),
            CONTENT_TOOL_TEXT,
            plain(14, " β "),
            END_MESSAGE,
            CONTENT_TOOL_ERROR,
            plain(15, "gamma\n"),
            END_MESSAGE,
            MESSAGE_MODEL,
            plain(16, "third-name"),
            CONTENT_THINKING,
            plain(17, "second  "),
        ];
        let got = parse_pieces(&pieces, &[]);
        assert_eq!(got.content, "\nalpha β gamma\n");
        assert_eq!(got.reasoning, "  first\nsecond  ");
        assert_eq!(got.reasoning_tokens, 9);
        assert!(got.calls.is_none());
        assert!(!got.rejected);
        assert!(got.open_think);
    }

    /// Mirrors `inkling2_reply_test.zig:75`.
    #[test]
    fn inkling2_parse_nested_scalar_and_escaped_json_and_empty_arguments_become_completed_calls_once() {
        let payload = r#"{"name":"lookup","args":{"nested":{"array":[1,true,null,"x"]},"scalar":-2.5,"escaped":"quote: \" slash: \\ line:\n snowman:☃"}}"#;
        let pieces = [
            MESSAGE_MODEL,
            plain(20, "a-header-name-that-is-not-the-function"),
            CONTENT_TOOL_JSON,
            plain(21, payload),
            END_MESSAGE,
            CONTENT_TOOL_JSON,
            plain(22, "{\"name\":\"empty\",\"args\":{}}"),
            END_MESSAGE,
        ];
        let tools = offered_tools(&["lookup", "empty"]);
        let got = parse_pieces(&pieces, &tools);
        assert_eq!(got.content, "");
        assert_eq!(got.reasoning, "");
        assert_eq!(got.reasoning_tokens, 0);
        assert!(!got.rejected);
        assert!(!got.open_think);
        let calls = got.calls.expect("calls");
        assert_eq!(calls.len(), 2);
        let arguments = r#"{"nested":{"array":[1,true,null,"x"]},"scalar":-2.5,"escaped":"quote: \" slash: \\ line:\n snowman:☃"}"#;
        expect_call(Some(&calls), 0, "lookup", arguments);
        expect_call(Some(&calls), 1, "empty", "{}");
    }

    /// Mirrors `inkling2_reply_test.zig:110`.
    #[test]
    fn inkling2_parse_malformed_json_envelopes_are_rejected_without_leaking_their_payloads() {
        let bad_payloads = [
            "",
            "{",
            "[]",
            "{}",
            "{\"name\":1,\"args\":{}}",
            "{\"name\":\"lookup\"}",
            "{\"name\":\"lookup\",\"args\":[]}",
            "{\"name\":\"lookup\",\"args\":null}",
            "{\"name\":\"lookup\",\"args\":{},}",
            "{\"name\":\"lookup\",\"args\":{}} trailing",
        ];
        let tools = offered_tools(&["lookup"]);
        for (n, payload) in bad_payloads.iter().enumerate() {
            let pieces = [
                CONTENT_TOOL_JSON,
                plain(u32::try_from(1000 + n).unwrap(), payload),
                END_MESSAGE,
            ];
            let got = parse_pieces(&pieces, &tools);
            assert!(got.rejected);
            assert!(got.calls.is_none());
            assert_eq!(got.content, "");
            assert_eq!(got.reasoning, "");
            assert!(!got.open_think);
        }
    }

    /// Mirrors `inkling2_reply_test.zig:141`.
    #[test]
    fn inkling2_parse_an_unoffered_name_is_rejected_and_earlier_completed_output_survives_a_later_bad_call()
    {
        let tools = offered_tools(&["lookup"]);
        let unoffered = [
            CONTENT_TOOL_JSON,
            plain(30, "{\"name\":\"not-offered\",\"args\":{}}"),
            END_MESSAGE,
        ];
        let rejected = parse_pieces(&unoffered, &tools);
        assert!(rejected.rejected);
        assert!(rejected.calls.is_none());
        assert_eq!(rejected.content, "");

        let pieces = [
            CONTENT_THINKING,
            plain(31, "kept reasoning"),
            END_MESSAGE,
            CONTENT_TEXT,
            plain(32, "kept content"),
            END_MESSAGE,
            CONTENT_TOOL_JSON,
            plain(33, "{\"name\":\"lookup\",\"args\":{\"x\":1}}"),
            END_MESSAGE,
            CONTENT_TOOL_JSON,
            plain(34, "{\"name\":\"not-offered\",\"args\":{}}"),
            END_MESSAGE,
        ];
        let got = parse_pieces(&pieces, &tools);
        assert!(got.rejected);
        assert_eq!(got.content, "kept content");
        assert_eq!(got.reasoning, "kept reasoning");
        assert_eq!(got.reasoning_tokens, 3);
        let calls = got.calls.expect("calls");
        assert_eq!(calls.len(), 1);
        expect_call(Some(&calls), 0, "lookup", "{\"x\":1}");
        assert!(!got.open_think);
    }

    /// Mirrors `inkling2_reply_test.zig:174`.
    #[test]
    fn inkling2_parse_every_truncation_class_retains_only_its_complete_blocks_and_partial_text_channels()
    {
        struct Case {
            pieces: Vec<Piece>,
            content: &'static str,
            reasoning: &'static str,
            reasoning_tokens: usize,
            rejected: bool,
            open_think: bool,
        }
        let cases = vec![
            Case { pieces: vec![], content: "", reasoning: "", reasoning_tokens: 0, rejected: false, open_think: false },
            Case { pieces: vec![MESSAGE_MODEL], content: "", reasoning: "", reasoning_tokens: 0, rejected: false, open_think: false },
            Case { pieces: vec![MESSAGE_MODEL, plain(40, "unfinished-name")], content: "", reasoning: "", reasoning_tokens: 0, rejected: false, open_think: false },
            Case { pieces: vec![plain(41, "not-in-a-block")], content: "not-in-a-block", reasoning: "", reasoning_tokens: 0, rejected: false, open_think: false },
            Case { pieces: vec![END_MESSAGE], content: "", reasoning: "", reasoning_tokens: 0, rejected: false, open_think: false },
            Case { pieces: vec![CONTENT_THINKING], content: "", reasoning: "", reasoning_tokens: 1, rejected: false, open_think: true },
            Case { pieces: vec![MESSAGE_MODEL, CONTENT_THINKING, plain(42, "partial thought")], content: "", reasoning: "partial thought", reasoning_tokens: 3, rejected: false, open_think: true },
            Case { pieces: vec![CONTENT_TEXT], content: "", reasoning: "", reasoning_tokens: 0, rejected: false, open_think: false },
            Case { pieces: vec![MESSAGE_MODEL, CONTENT_TEXT, plain(43, "partial answer")], content: "partial answer", reasoning: "", reasoning_tokens: 0, rejected: false, open_think: false },
            Case { pieces: vec![CONTENT_TOOL_TEXT, plain(44, "partial tool text")], content: "partial tool text", reasoning: "", reasoning_tokens: 0, rejected: false, open_think: false },
            Case { pieces: vec![CONTENT_TOOL_JSON], content: "", reasoning: "", reasoning_tokens: 0, rejected: true, open_think: false },
            Case { pieces: vec![CONTENT_TOOL_JSON, plain(45, "{\"name\":\"lookup\",\"args\":{")], content: "", reasoning: "", reasoning_tokens: 0, rejected: true, open_think: false },
            Case { pieces: vec![CONTENT_TOOL_JSON, plain(46, "{\"name\":\"lookup\",\"args\":{}}")], content: "", reasoning: "", reasoning_tokens: 0, rejected: true, open_think: false },
            Case { pieces: vec![CONTENT_THINKING, plain(47, "done"), END_MESSAGE, CONTENT_TEXT, plain(48, "answer"), END_MESSAGE, MESSAGE_MODEL, plain(49, "unfinished-next-header")], content: "answer", reasoning: "done", reasoning_tokens: 3, rejected: false, open_think: false },
        ];
        let tools = offered_tools(&["lookup"]);
        for case in &cases {
            let got = parse_pieces(&case.pieces, &tools);
            assert_eq!(got.content, case.content);
            assert_eq!(got.reasoning, case.reasoning);
            assert_eq!(got.reasoning_tokens, case.reasoning_tokens);
            assert_eq!(got.rejected, case.rejected);
            assert_eq!(got.open_think, case.open_think);
            assert!(got.calls.is_none());
        }
    }

    /// Mirrors `inkling2_reply_test.zig:236`.
    #[test]
    fn inkling2_parse_a_sampling_end_closes_nothing_so_ignore_eos_text_goes_on_and_open_channels_stay_reported()
    {
        let closed = [
            MESSAGE_MODEL,
            CONTENT_TEXT,
            plain(50, "shown"),
            END_MESSAGE,
            END_SAMPLING,
            MESSAGE_MODEL,
            CONTENT_TEXT,
            plain(51, " next"),
            END_MESSAGE,
        ];
        let done = parse_pieces(&closed, &[]);
        assert_eq!(done.content, "shown next");
        assert!(!done.rejected);
        assert!(!done.open_think);

        let thinking = [CONTENT_THINKING, plain(52, "open thought"), END_SAMPLING];
        let open = parse_pieces(&thinking, &[]);
        assert_eq!(open.reasoning, "open thought");
        assert_eq!(open.content, "");
        assert!(open.open_think);
        assert!(!open.rejected);

        let tools = offered_tools(&["lookup"]);
        let tool = [
            CONTENT_TOOL_JSON,
            plain(54, "{\"name\":\"lookup\",\"args\":{}}"),
            END_SAMPLING,
        ];
        let incomplete = parse_pieces(&tool, &tools);
        assert!(incomplete.rejected);
        assert_eq!(incomplete.rejected_calls, 1);
        assert!(incomplete.calls.is_none());
        assert_eq!(incomplete.content, "");
        assert!(!incomplete.open_think);
    }

    /// Mirrors `inkling2_reply_test.zig:274`.
    #[test]
    fn inkling2_parse_literal_control_spellings_on_ordinary_token_ids_remain_payload() {
        let pieces = [
            CONTENT_TEXT,
            plain(60, "<|content_thinking|>"),
            plain(61, " and "),
            plain(62, "<|end_message|>"),
            plain(63, "<|content_model_end_sampling|>"),
            END_MESSAGE,
            CONTENT_THINKING,
            plain(64, "<|content_text|>"),
            END_MESSAGE,
            CONTENT_TEXT,
            plain(65, "tail"),
            END_MESSAGE,
        ];
        let got = parse_pieces(&pieces, &[]);
        assert_eq!(
            got.content,
            "<|content_thinking|> and <|end_message|><|content_model_end_sampling|>tail"
        );
        assert_eq!(got.reasoning, "<|content_text|>");
        assert_eq!(got.reasoning_tokens, 3);
        assert!(!got.rejected);
        assert!(!got.open_think);
    }

    /// Mirrors `inkling2_reply_test.zig:303`.
    #[test]
    fn inkling2_parse_reparsing_every_token_prefix_is_monotonic_and_never_exposes_incomplete_json() {
        let pieces = [
            MESSAGE_MODEL,
            plain(70, "reasoner"),
            CONTENT_THINKING,
            plain(71, "why"),
            END_MESSAGE,
            MESSAGE_MODEL,
            plain(72, "speaker"),
            CONTENT_TEXT,
            plain(73, "before"),
            END_MESSAGE,
            MESSAGE_MODEL,
            plain(74, "lookup"),
            CONTENT_TOOL_JSON,
            plain(75, "{\"name\":\"lookup\",\"args\":{\"x\":1}}"),
            END_MESSAGE,
            CONTENT_TOOL_ERROR,
            plain(76, "after"),
            END_MESSAGE,
            END_SAMPLING,
            CONTENT_TEXT,
            plain(77, "next"),
            END_MESSAGE,
        ];
        let tools = offered_tools(&["lookup"]);
        let mut previous_content = String::new();
        let mut previous_reasoning = String::new();
        let mut previous_reasoning_tokens = 0usize;
        let mut previous_calls = 0usize;
        for n in 0..=pieces.len() {
            let got = parse_pieces(&pieces[..n], &tools);
            assert!(got.content.starts_with(&previous_content));
            assert!(got.reasoning.starts_with(&previous_reasoning));
            assert!(got.reasoning_tokens >= previous_reasoning_tokens);
            let call_count = got.calls.as_ref().map_or(0, Vec::len);
            assert!(call_count >= previous_calls);
            assert_eq!(call_count, usize::from(n >= 15));
            assert_eq!(got.reasoning_tokens, if n < 3 { 0 } else { n.min(5) });
            assert_eq!(got.open_think, n == 3 || n == 4);
            assert_eq!(got.rejected, n == 13 || n == 14);
            if call_count > 0 {
                expect_call(got.calls.as_ref(), 0, "lookup", "{\"x\":1}");
            }
            assert!(!got.content.contains("{\"name\""));
            previous_content = got.content;
            previous_reasoning = got.reasoning;
            previous_reasoning_tokens = got.reasoning_tokens;
            previous_calls = call_count;
        }
        let final_reply = parse_pieces(&pieces, &tools);
        assert_eq!(final_reply.content, "beforeafternext");
        assert_eq!(final_reply.reasoning, "why");
        assert_eq!(final_reply.reasoning_tokens, 5);
        assert_eq!(final_reply.calls.as_ref().map_or(0, Vec::len), 1);
        assert!(!final_reply.rejected);
        assert!(!final_reply.open_think);
    }

    /// Mirrors `inkling2_reply_test.zig:378`.
    #[test]
    fn inkling2_parse_the_tokenizers_other_special_tokens_inside_a_block_are_never_payload_whole_or_streamed()
    {
        let pieces = [
            MESSAGE_MODEL,
            CONTENT_THINKING,
            plain(70, "think"),
            END_OF_TEXT,
            plain(71, "ing"),
            END_MESSAGE,
            MESSAGE_MODEL,
            CONTENT_TEXT,
            plain(72, "A"),
            UNUSED,
            plain(73, "B"),
            END_OF_TEXT,
            plain(74, "C"),
            CONTENT_XML,
            plain(75, "D"),
            UNUSED,
            END_MESSAGE,
        ];
        let whole = parse_pieces(&pieces, &[]);
        assert_eq!(whole.reasoning, "thinking");
        assert_eq!(whole.content, "ABCD");
        let ids: Vec<u32> = pieces.iter().map(|p| p.id).collect();
        let mut stream = Stream::new(Fake::new(&pieces));
        let mut last = NativeResult::default();
        for n in 1..=ids.len() {
            last = stream.extend(&ids[..n], &[]);
        }
        assert_eq!(last.reasoning, "thinking");
        assert_eq!(last.content, "ABCD");
    }

    /// Mirrors `inkling2_reply_test.zig:411`.
    #[test]
    fn inkling2_parse_a_new_message_inside_an_unclosed_block_closes_it_so_its_tool_call_parses() {
        let tools = offered_tools(&["lookup"]);
        let pieces = [
            MESSAGE_MODEL,
            CONTENT_TEXT,
            plain(80, "Hi"),
            MESSAGE_MODEL,
            plain(81, "lookup"),
            CONTENT_TOOL_JSON,
            plain(82, "{\"name\":\"lookup\",\"args\":{\"q\":1}}"),
            END_MESSAGE,
        ];
        let got = parse_pieces(&pieces, &tools);
        assert_eq!(got.content, "Hi");
        expect_call(got.calls.as_ref(), 0, "lookup", "{\"q\":1}");
        assert!(!got.rejected);

        let open_call = [
            MESSAGE_MODEL,
            CONTENT_TOOL_JSON,
            plain(83, "{\"name\":\"lookup\",\"args\":{}}"),
            MESSAGE_MODEL,
            CONTENT_TEXT,
            plain(84, "after"),
            END_MESSAGE,
        ];
        let cut = parse_pieces(&open_call, &tools);
        assert_eq!(cut.content, "after");
        assert!(cut.calls.is_none());
        assert_eq!(cut.rejected_calls, 1);
    }

    /// Mirrors `inkling2_reply_test.zig:436`.
    #[test]
    fn inkling2_parse_every_refused_call_is_counted_unoffered_malformed_and_unfinished() {
        let tools = offered_tools(&["lookup"]);
        let pieces = [
            MESSAGE_MODEL,
            CONTENT_TOOL_JSON,
            plain(90, "{\"name\":\"other\",\"args\":{}}"),
            END_MESSAGE,
            MESSAGE_MODEL,
            CONTENT_TOOL_JSON,
            plain(91, "{\"name\":"),
            END_MESSAGE,
            MESSAGE_MODEL,
            CONTENT_TOOL_JSON,
            plain(92, "{\"name\":\"lookup\",\"args\":{}}"),
            END_MESSAGE,
            MESSAGE_MODEL,
            CONTENT_TOOL_JSON,
            plain(93, "{\"name\":\"lookup\""),
        ];
        let got = parse_pieces(&pieces, &tools);
        assert_eq!(got.rejected_calls, 3);
        expect_call(got.calls.as_ref(), 0, "lookup", "{}");
    }

    /// Port-added: mirrors `inkling2_reply_test.zig:464`'s linear-decode guarantee
    /// through growing prefixes with the stop-string raw tracking on.
    #[test]
    fn inkling2_parse_a_stop_string_costs_streamed_frames_no_whole_reply_decode() {
        let mut pieces = vec![MESSAGE_MODEL, CONTENT_TEXT];
        for i in 0..64u32 {
            pieces.push(plain(100 + i, "x"));
        }
        pieces.push(END_MESSAGE);
        let ids: Vec<u32> = pieces.iter().map(|p| p.id).collect();
        let mut stream = Stream::new(Fake::new(&pieces));
        stream.track_raw = true;
        DECODED_IDS.store(0, Ordering::SeqCst);
        for n in 1..=ids.len() {
            let _ = stream.extend(&ids[..n], &[]);
        }
        let done = stream.done();
        assert_eq!(done.content.len(), 64);
        assert!(DECODED_IDS.load(Ordering::SeqCst) <= 2 * ids.len());
        // A fake with token-local bytes keeps exact raw text too.
        assert!(!stream.raw_ok);
    }

    /// Port-added: user, system and tool headers are foreign turns; only a
    /// later model header makes their blocks invisible again.
    #[test]
    fn inkling2_parse_foreign_user_system_and_tool_turns_are_never_the_reply() {
        let pieces = [
            MESSAGE_USER,
            plain(200, "ignored"),
            MESSAGE_SYSTEM,
            plain(201, "ignored2"),
            MESSAGE_MODEL,
            CONTENT_TEXT,
            plain(202, "kept"),
            END_MESSAGE,
            MESSAGE_TOOL,
            CONTENT_TEXT,
            plain(203, "ignored3"),
            END_MESSAGE,
            MESSAGE_MODEL,
            CONTENT_TEXT,
            plain(204, "answer"),
            END_MESSAGE,
        ];
        let got = parse_pieces(&pieces, &[]);
        assert_eq!(got.content, "keptanswer");
        assert_eq!(got.reasoning, "");
        assert!(got.calls.is_none());
        assert!(!got.rejected);
    }
}
