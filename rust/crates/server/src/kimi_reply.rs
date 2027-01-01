//! XTML replies use actual added-token controls; ordinary text spelling those controls
//! remains literal.
//!
//! Port of `zig/src/server/kimi_reply.zig` (327 lines) and the response half of
//! `kimi_text.zig`'s reader contract. The allocator and `model_text.Text`
//! vtable are replaced by the safe [`KimiText`] trait (`token_id`, `decode`,
//! `is_added`, `token_bytes`); `parse` and `Stream::extend` are infallible
//! here because upstream's only error is the allocator. `chat_kimi.zig`'s
//! streaming adapter and the server's concrete Kimi text provider remain
//! unwired host gaps (`hf_text.rs` still records Kimi native rendering as
//! unsupported).

use serde_json::{Map, Value};

use crate::json_parse;
use crate::json_write::{Options, dumps_with};
use crate::kimi_values::{self as values, KimiError};
use crate::native_reply::Result as NativeResult;
use crate::tool_specs;

/// The `model_text.Text` vtable subset the reply reader reads. Upstream calls
/// these through `mt.Text` (`kimi_reply.zig`).
pub trait KimiText {
    /// Whether the provider implements `token_bytes` (upstream's
    /// `vtable.token_bytes != null` check).
    fn supports_token_bytes(&self) -> bool {
        true
    }
    fn token_id(&self, piece: &str) -> Option<u32>;
    fn decode(&self, ids: &[u32]) -> String;
    fn is_added(&self, id: u32) -> bool;
    fn token_bytes(&self, id: u32) -> Option<&[u8]>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tag {
    Message,
    Think,
    Response,
    Tools,
    Call,
    Argument,
    Json,
}

impl Tag {
    fn parse(name: &str) -> Option<Tag> {
        match name {
            "message" => Some(Tag::Message),
            "think" => Some(Tag::Think),
            "response" => Some(Tag::Response),
            "tools" => Some(Tag::Tools),
            "call" => Some(Tag::Call),
            "argument" => Some(Tag::Argument),
            "json" => Some(Tag::Json),
            _ => None,
        }
    }
}

struct Header {
    tag: Tag,
    attrs: Map<String, Value>,
}

fn header(text: &str) -> Option<Header> {
    let end = text.find(' ').unwrap_or(text.len());
    let tag = Tag::parse(&text[..end])?;
    let mut attrs = Map::new();
    let bytes = text.as_bytes();
    let mut at = end;
    while at < text.len() {
        if bytes[at] != b' ' {
            return None;
        }
        at += 1;
        let key_end = text[at..].find("=\"")? + at;
        if key_end == at {
            return None;
        }
        let key = text[at..key_end].to_string();
        let start = key_end + 2;
        let stop = text[start..].find('"')? + start;
        if attrs.contains_key(&key) {
            return None;
        }
        let quotes = text[start..stop].replace("&quot;", "\"");
        let decoded = quotes.replace("&amp;", "&");
        attrs.insert(key, Value::String(decoded));
        at = stop + 1;
    }
    Some(Header { tag, attrs })
}

fn attr_str<'a>(attrs: &'a Map<String, Value>, key: &str) -> &'a str {
    attrs.get(key).and_then(Value::as_str).unwrap_or("")
}

struct Reader<'a> {
    offered: &'a [Value],
    stack: Vec<Tag>,
    content: Vec<u8>,
    thought: Vec<u8>,
    calls: Vec<Value>,
    body: Vec<u8>,
    name: String,
    index: String,
    key: String,
    kind: String,
    args: Option<Map<String, Value>>,
    argument_wire: Vec<u8>,
    raw_object: Option<String>,
    rejected: bool,
    bad_call: bool,
    reasoning_tokens: usize,
}

impl<'a> Reader<'a> {
    fn new(offered: &'a [Value]) -> Reader<'a> {
        Reader {
            offered,
            stack: Vec::new(),
            content: Vec::new(),
            thought: Vec::new(),
            calls: Vec::new(),
            body: Vec::new(),
            name: String::new(),
            index: String::new(),
            key: String::new(),
            kind: String::new(),
            args: None,
            argument_wire: Vec::new(),
            raw_object: None,
            rejected: false,
            bad_call: false,
            reasoning_tokens: 0,
        }
    }

    fn top(&self) -> Tag {
        self.stack.last().copied().unwrap_or(Tag::Message)
    }

    fn prose<T: KimiText + ?Sized>(&mut self, text: &T, ids: &[u32]) -> Result<(), KimiError> {
        let s = text.decode(ids);
        match self.top() {
            Tag::Think => {
                self.thought.extend_from_slice(s.as_bytes());
                self.reasoning_tokens += ids.len();
            }
            Tag::Response => self.content.extend_from_slice(s.as_bytes()),
            Tag::Argument | Tag::Json => self.body.extend_from_slice(s.as_bytes()),
            _ => {
                if !s
                    .trim_matches(|c: char| matches!(c, ' ' | '\t' | '\r' | '\n'))
                    .is_empty()
                {
                    self.rejected = true;
                    self.bad_call = true;
                }
            }
        }
        Ok(())
    }

    fn open(&mut self, h: Header) -> Result<(), KimiError> {
        let parent = self.top();
        let attrs_valid = match h.tag {
            Tag::Call => {
                h.attrs.len() == 2 && h.attrs.contains_key("tool") && h.attrs.contains_key("index")
            }
            Tag::Argument => {
                h.attrs.len() == 2 && h.attrs.contains_key("key") && h.attrs.contains_key("type")
            }
            Tag::Json => h.attrs.len() == 1 && h.attrs.contains_key("type"),
            _ => h.attrs.is_empty(),
        };
        let valid = attrs_valid
            && match h.tag {
                Tag::Think | Tag::Response | Tag::Tools => parent == Tag::Message,
                Tag::Call => parent == Tag::Tools,
                Tag::Argument | Tag::Json => parent == Tag::Call,
                Tag::Message => false,
            };
        if !valid {
            self.rejected = true;
            self.bad_call = true;
        }
        if h.tag == Tag::Call {
            self.name = attr_str(&h.attrs, "tool").to_string();
            self.index = attr_str(&h.attrs, "index").to_string();
            self.args = Some(Map::new());
            self.argument_wire.clear();
            self.raw_object = None;
            self.bad_call = self.rejected || !valid || self.name.is_empty();
            let index: usize = self.index.parse().unwrap_or(0);
            if index != self.calls.len() + 1 {
                self.bad_call = true;
            }
        } else if h.tag == Tag::Argument || h.tag == Tag::Json {
            self.body.clear();
            self.key = attr_str(&h.attrs, "key").to_string();
            self.kind = attr_str(&h.attrs, "type").to_string();
            if h.tag == Tag::Json && self.kind != "object" {
                self.bad_call = true;
            }
        }
        self.stack.push(h.tag);
        Ok(())
    }

    fn close(&mut self, h: Header) -> Result<(), KimiError> {
        if !h.attrs.is_empty() || self.stack.is_empty() || h.tag != self.top() {
            self.rejected = true;
            self.bad_call = true;
            return Ok(());
        }
        self.stack.pop();
        match h.tag {
            Tag::Argument | Tag::Json => {
                let args = match self.args.as_mut() {
                    Some(args) => args,
                    None => return Ok(()),
                };
                let mut v = Value::String(String::from_utf8_lossy(&self.body).into_owned());
                if self.kind != "string" {
                    match json_parse::parse(&self.body) {
                        Ok(item) => v = item,
                        Err(_) => {
                            self.bad_call = true;
                            return Ok(());
                        }
                    }
                    if values::kind(&v) != self.kind {
                        self.bad_call = true;
                    }
                }
                if h.tag == Tag::Json {
                    if !matches!(v, Value::Object(_))
                        || !args.is_empty()
                        || self.raw_object.is_some()
                    {
                        self.bad_call = true;
                    } else if let Value::Object(object) = v {
                        *args = object;
                        self.raw_object = Some(String::from_utf8_lossy(&self.body).into_owned());
                    }
                } else if args.contains_key(&self.key) || self.raw_object.is_some() {
                    self.bad_call = true;
                } else {
                    if !args.is_empty() {
                        self.argument_wire.push(b',');
                    }
                    let key_json = dumps_with(
                        &Value::String(self.key.clone()),
                        &Options {
                            ascii: false,
                            compact: true,
                        },
                    );
                    self.argument_wire.extend_from_slice(key_json.as_bytes());
                    self.argument_wire.push(b':');
                    let literal = if matches!(v, Value::String(_)) {
                        dumps_with(
                            &v,
                            &Options {
                                ascii: false,
                                compact: true,
                            },
                        )
                    } else {
                        String::from_utf8_lossy(&self.body).into_owned()
                    };
                    self.argument_wire.extend_from_slice(literal.as_bytes());
                    args.insert(self.key.clone(), v);
                }
            }
            Tag::Call => {
                let known = self
                    .offered
                    .iter()
                    .any(|tool| tool_specs::tool_name(tool) == self.name);
                if self.bad_call || !known {
                    self.rejected = true;
                    return Ok(());
                }
                let mut f = Map::new();
                f.insert("name".into(), Value::String(self.name.clone()));
                let arguments = self.raw_object.clone().unwrap_or_else(|| {
                    format!("{{{}}}", String::from_utf8_lossy(&self.argument_wire))
                });
                f.insert("arguments".into(), Value::String(arguments));
                let mut c = Map::new();
                c.insert("id".into(), Value::String(format!("call_{}", self.index)));
                c.insert("type".into(), Value::String("function".into()));
                c.insert("function".into(), Value::Object(f));
                self.calls.push(Value::Object(c));
            }
            _ => {}
        }
        Ok(())
    }

    fn result(&self) -> NativeResult {
        NativeResult {
            content: String::from_utf8_lossy(&self.content).into_owned(),
            reasoning: String::from_utf8_lossy(&self.thought).into_owned(),
            calls: if !self.rejected && !self.calls.is_empty() {
                Some(self.calls.clone())
            } else {
                None
            },
            reasoning_tokens: self.reasoning_tokens,
            rejected: self.rejected,
            open_think: self.top() == Tag::Think,
            ..NativeResult::default()
        }
    }
}

/// The prompt already opens an assistant message and its first channel; only
/// complete calls are executable (`parse` kimi_reply.zig:171).
pub fn parse<T: KimiText + ?Sized>(
    text: &T,
    ids: &[u32],
    thinking: bool,
    offered: &[Value],
) -> NativeResult {
    let mut r = Reader::new(offered);
    r.stack.push(Tag::Message);
    r.stack
        .push(if thinking { Tag::Think } else { Tag::Response });
    let Some(open) = text.token_id("<|open|>") else {
        return literal(text, ids);
    };
    let Some(close) = text.token_id("<|close|>") else {
        return literal(text, ids);
    };
    let Some(sep) = text.token_id("<|sep|>") else {
        return literal(text, ids);
    };
    let Some(end) = text.token_id("<|end_of_msg|>") else {
        return literal(text, ids);
    };
    let mut at: usize = 0;
    while at < ids.len() {
        let token = ids[at];
        if token == end {
            break;
        }
        if token == open || token == close {
            let start = at + 1;
            at = start;
            while at < ids.len() && !text.is_added(ids[at]) {
                at += 1;
            }
            if at == ids.len() {
                break;
            }
            let h = if ids[at] == sep {
                header(&text.decode(&ids[start..at]))
            } else {
                None
            };
            if let Some(tag) = h {
                let _ = if token == open {
                    r.open(tag)
                } else {
                    r.close(tag)
                };
            } else {
                r.rejected = true;
                r.bad_call = true;
            }
            at += 1;
        } else if text.is_added(token) {
            r.rejected = true;
            r.bad_call = true;
            at += 1;
        } else {
            let start = at;
            while at < ids.len() && !text.is_added(ids[at]) {
                at += 1;
            }
            let _ = r.prose(text, &ids[start..at]);
        }
    }
    r.result()
}

fn literal<T: KimiText + ?Sized>(text: &T, ids: &[u32]) -> NativeResult {
    NativeResult {
        content: text.decode(ids),
        reasoning: String::new(),
        calls: None,
        reasoning_tokens: 0,
        rejected: true,
        ..NativeResult::default()
    }
}

/// The same reader, advanced only through new tokens; an incomplete header stays
/// at its opener (`Stream` kimi_reply.zig:211).
pub struct Stream<'a> {
    reader: Reader<'a>,
    open_id: u32,
    close_id: u32,
    sep_id: u32,
    end_id: u32,
    at: usize,
    ended: bool,
    revised: bool,
    /// An id with no bytes: the reply goes to the whole parse, which decodes it
    /// as main does.
    pub fallback: bool,
    raw: Vec<u8>,
    ignored: Vec<u8>,
    pending: [u8; 3],
    pending_len: usize,
    preview: usize,
}

fn utf8_sequence_len(b: u8) -> Option<usize> {
    match b {
        0x00..=0x7f => Some(1),
        0xc2..=0xdf => Some(2),
        0xe0..=0xef => Some(3),
        0xf0..=0xf4 => Some(4),
        _ => None,
    }
}

/// Only an incomplete UTF-8 sequence at the end can change when a later token
/// supplies more bytes (`tail` kimi_reply.zig:228).
fn tail(bytes: &[u8]) -> usize {
    for i in bytes.len().saturating_sub(3)..bytes.len() {
        let Some(n) = utf8_sequence_len(bytes[i]) else {
            continue;
        };
        if n > bytes.len() - i {
            return i;
        }
    }
    bytes.len()
}

fn append_lossy(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(String::from_utf8_lossy(bytes).as_bytes());
}

impl<'a> Stream<'a> {
    /// `Stream.init`: None when the text provider has no `token_bytes`, or lacks
    /// the four controls (`kimi_reply.zig:221`).
    pub fn init<T: KimiText + ?Sized>(
        text: &T,
        thinking: bool,
        offered: &'a [Value],
    ) -> Option<Stream<'a>> {
        if !text.supports_token_bytes() {
            return None;
        }
        let open_id = text.token_id("<|open|>")?;
        let close_id = text.token_id("<|close|>")?;
        let sep_id = text.token_id("<|sep|>")?;
        let end_id = text.token_id("<|end_of_msg|>")?;
        let mut reader = Reader::new(offered);
        reader.stack.push(Tag::Message);
        reader
            .stack
            .push(if thinking { Tag::Think } else { Tag::Response });
        Some(Stream {
            reader,
            open_id,
            close_id,
            sep_id,
            end_id,
            at: 0,
            ended: false,
            revised: false,
            fallback: false,
            raw: Vec::new(),
            ignored: Vec::new(),
            pending: [0; 3],
            pending_len: 0,
            preview: 0,
        })
    }

    /// Whether the last extend revised a previewed tail (upstream `revised`).
    #[must_use]
    pub fn revised(&self) -> bool {
        self.revised
    }

    fn prose<T: KimiText + ?Sized>(&mut self, text: &T, ids: &[u32]) {
        self.raw.clear();
        self.raw
            .extend_from_slice(&self.pending[..self.pending_len]);
        for &id in ids {
            let Some(bytes) = text.token_bytes(id) else {
                self.fallback = true;
                return;
            };
            self.raw.extend_from_slice(bytes);
        }
        if self.preview > 0 {
            self.revised = true;
        }
        let top = self.reader.top();
        let cut = tail(&self.raw);
        let previous = self.preview;
        let preview;
        if top == Tag::Think {
            let out = &mut self.reader.thought;
            if previous > 0 {
                out.truncate(out.len() - previous);
            }
            append_lossy(out, &self.raw[..cut]);
            let stable = out.len();
            append_lossy(out, &self.raw[cut..]);
            preview = out.len() - stable;
            self.reader.reasoning_tokens += ids.len();
        } else if top == Tag::Response {
            let out = &mut self.reader.content;
            if previous > 0 {
                out.truncate(out.len() - previous);
            }
            append_lossy(out, &self.raw[..cut]);
            let stable = out.len();
            append_lossy(out, &self.raw[cut..]);
            preview = out.len() - stable;
        } else if top == Tag::Argument || top == Tag::Json {
            let out = &mut self.reader.body;
            if previous > 0 {
                out.truncate(out.len() - previous);
            }
            append_lossy(out, &self.raw[..cut]);
            let stable = out.len();
            append_lossy(out, &self.raw[cut..]);
            preview = out.len() - stable;
        } else {
            self.ignored.clear();
            append_lossy(&mut self.ignored, &self.raw[..cut]);
            let stable = self.ignored.len();
            append_lossy(&mut self.ignored, &self.raw[cut..]);
            preview = self.ignored.len() - stable;
            if self
                .ignored
                .iter()
                .any(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            {
                self.reader.rejected = true;
                self.reader.bad_call = true;
            }
        }
        self.preview = preview;
        self.pending_len = self.raw.len() - cut;
        self.pending[..self.pending_len].copy_from_slice(&self.raw[cut..]);
    }

    /// Advances through `ids` (`extend` kimi_reply.zig:271).
    pub fn extend<T: KimiText + ?Sized>(&mut self, text: &T, ids: &[u32]) -> NativeResult {
        self.revised = false;
        while !self.ended && !self.fallback && self.at < ids.len() {
            let token = ids[self.at];
            if token == self.end_id {
                self.ended = true;
                break;
            }
            if text.is_added(token) {
                self.pending_len = 0;
                self.preview = 0;
                if token == self.open_id || token == self.close_id {
                    let start = self.at + 1;
                    let mut end = start;
                    while end < ids.len() && !text.is_added(ids[end]) {
                        end += 1;
                    }
                    if end == ids.len() {
                        break;
                    }
                    let h = if ids[end] == self.sep_id {
                        header(&text.decode(&ids[start..end]))
                    } else {
                        None
                    };
                    if let Some(tag) = h {
                        let _ = if token == self.open_id {
                            self.reader.open(tag)
                        } else {
                            self.reader.close(tag)
                        };
                    } else {
                        self.reader.rejected = true;
                        self.reader.bad_call = true;
                    }
                    self.at = end + 1;
                } else {
                    self.reader.rejected = true;
                    self.reader.bad_call = true;
                    self.at += 1;
                }
            } else {
                let start = self.at;
                while self.at < ids.len() && !text.is_added(ids[self.at]) {
                    self.at += 1;
                }
                self.prose(text, &ids[start..self.at]);
            }
        }
        self.reader.result()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_write::dumps;
    use std::collections::HashMap;

    /// The hermetic byte tokenizer of `kimi_text_test.zig:7 synthetic`.
    struct Synthetic {
        pieces: Vec<Vec<u8>>,
        specials: Vec<Vec<u8>>,
        vocab: HashMap<Vec<u8>, u32>,
    }

    impl Synthetic {
        fn new() -> Synthetic {
            let mut pieces: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
            pieces.push(b"ab".to_vec());
            let named = ["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"];
            let specials: Vec<Vec<u8>> = (0..256)
                .map(|i| {
                    if i < named.len() {
                        named[i].as_bytes().to_vec()
                    } else {
                        format!("<|reserved_token_{}|>", 257 + i).into_bytes()
                    }
                })
                .collect();
            let mut s = Synthetic {
                pieces,
                specials,
                vocab: HashMap::new(),
            };
            // tokenString for ordinary pieces uses the GPT-2 byte alphabet.
            for id in 0..=256usize {
                let bytes = &s.pieces[id];
                let mut out = String::new();
                for &b in bytes {
                    let cp = tensorfold_core::tokenizer::fast_bpe::byte_chars[usize::from(b)];
                    out.push(char::from_u32(cp).unwrap());
                }
                s.vocab.insert(out.into_bytes(), id as u32);
            }
            s
        }

        fn encode_ordinary(&self, s: &[u8], out: &mut Vec<u32>) {
            let mut i = 0;
            while i < s.len() {
                if s[i] == b'a' && i + 1 < s.len() && s[i + 1] == b'b' {
                    out.push(256);
                    i += 2;
                } else {
                    out.push(u32::from(s[i]));
                    i += 1;
                }
            }
        }

        fn encode_mode(&self, s: &str, allow_special: bool) -> Vec<u32> {
            let bytes = s.as_bytes();
            let mut out = Vec::new();
            let mut i = 0;
            let mut ordinary_start = 0;
            while i < bytes.len() {
                let hit = if allow_special {
                    self.specials
                        .iter()
                        .enumerate()
                        .find(|(_, name)| bytes[i..].starts_with(name))
                } else {
                    None
                };
                if let Some((index, name)) = hit {
                    self.encode_ordinary(&bytes[ordinary_start..i], &mut out);
                    out.push(257 + index as u32);
                    i += name.len();
                    ordinary_start = i;
                } else {
                    i += 1;
                }
            }
            self.encode_ordinary(&bytes[ordinary_start..], &mut out);
            out
        }
    }

    impl KimiText for Synthetic {
        fn token_id(&self, piece: &str) -> Option<u32> {
            if let Some(i) = self
                .specials
                .iter()
                .position(|s| s.as_slice() == piece.as_bytes())
            {
                return Some(257 + i as u32);
            }
            self.vocab.get(piece.as_bytes()).copied()
        }
        fn decode(&self, ids: &[u32]) -> String {
            let mut raw = Vec::new();
            for &id in ids {
                match self.token_bytes(id) {
                    Some(bytes) => raw.extend_from_slice(bytes),
                    None => return "\u{fffd}".to_string(),
                }
            }
            String::from_utf8_lossy(&raw).into_owned()
        }
        fn is_added(&self, id: u32) -> bool {
            id >= 257 && id - 257 < 256
        }
        fn token_bytes(&self, id: u32) -> Option<&[u8]> {
            if id < 257 {
                return self.pieces.get(id as usize).map(Vec::as_slice);
            }
            self.specials.get((id - 257) as usize).map(Vec::as_slice)
        }
    }

    fn golden() -> Value {
        serde_json::from_str(include_str!("../fixtures/kimi/golden.json")).unwrap()
    }

    /// Calls JSON stringified the way upstream compares them (calls array or null).
    fn calls_json(calls: &Option<Vec<Value>>) -> String {
        match calls {
            Some(calls) => dumps(&Value::Array(calls.clone())),
            None => dumps(&Value::Null),
        }
    }

    fn assistant(text: &Synthetic, c: &Value) -> Vec<u32> {
        let segments = c["segments"].as_array().unwrap();
        let mut first = 0;
        while first < segments.len() && !values::field_is(&segments[first], "text", "assistant") {
            first += 1;
        }
        assert!(first < segments.len());
        while !segments[first]["allow_special"].as_bool().unwrap() {
            first += 1;
        }
        first += 1;
        assert!(values::field_is(&segments[first], "text", "<|open|>"));
        assert!(values::field_is(&segments[first + 1], "text", "think"));
        first += 3;
        let mut ids = Vec::new();
        for s in &segments[first..] {
            let piece = s["text"].as_str().unwrap();
            let part = if s["allow_special"].as_bool().unwrap() {
                text.encode_mode(piece, true)
            } else {
                text.encode_mode(piece, false)
            };
            ids.extend(part);
            if values::field_is(s, "text", "<|end_of_msg|>")
                && s["allow_special"].as_bool().unwrap()
            {
                break;
            }
        }
        ids
    }

    /// Upstream: `kimi_reply_test.zig:30` "Kimi replies read actual XTML controls
    /// and typed arguments from the release goldens".
    #[test]
    fn kimi_replies_read_actual_xtml_controls_and_typed_arguments_from_the_release_goldens() {
        let text = Synthetic::new();
        let fixture = golden();
        let tools = serde_json::json!([{"type":"function","function":{"name":"lookup"}}]);
        let tools = tools.as_array().unwrap();
        let mut tested = 0usize;
        for c in fixture["cases"].as_array().unwrap() {
            let id = c["id"].as_str().unwrap();
            let history = id == "history-reasoning";
            let calls = id == "tool-roundtrip";
            let invalid = id == "raw-json-tool-argument";
            if !history && !calls && !invalid {
                continue;
            }
            let ids = assistant(&text, c);
            let got = parse(&text, &ids, true, tools);
            tested += 1;
            if history {
                assert_eq!(" \nThink carefully.", got.reasoning);
                assert_eq!("Because.", got.content);
                assert!(got.calls.is_none() && !got.rejected);
                assert!(!got.open_think);
                assert!(parse(&text, &ids[0..1], true, tools).open_think);
            } else if calls {
                let found = got.calls.as_ref().unwrap();
                assert_eq!(2, found.len());
                let arguments = found[0]["function"]["arguments"].as_str().unwrap();
                assert!(arguments.contains("1e2"));
                assert!(arguments.contains("[1, 2]"));
                let v: Value = serde_json::from_str(arguments).unwrap();
                assert_eq!("<|open|>& \"x\"", v["q"].as_str().unwrap());
                assert_eq!(100.0, v["n"].as_f64().unwrap());
                assert_eq!(2, v["nested"].as_array().unwrap().len());
                assert!(!got.rejected);
                let unoffered = parse(&text, &ids, true, &[]);
                assert!(unoffered.calls.is_none() && unoffered.rejected);
            } else {
                assert!(got.calls.is_none() && got.rejected);
            }
            for cut in 0..ids.len() {
                let prefix = parse(&text, &ids[0..cut], true, tools);
                assert!(got.content.starts_with(&prefix.content));
                assert!(got.reasoning.starts_with(&prefix.reasoning));
            }
        }
        assert_eq!(3, tested);
    }

    /// Upstream: `kimi_reply_test.zig:76` "Kimi ordinary XTML and generic tool
    /// markup are literal prose, never executable calls".
    #[test]
    fn kimi_ordinary_xtml_and_generic_tool_markup_are_literal_prose_never_executable_calls() {
        let text = Synthetic::new();
        let literal = "<|close|>response<|sep|><|open|>tools<|sep|><tool_call>{\"name\":\"lookup\"}</tool_call>";
        let ids = text.encode_mode(literal, false);
        let got = parse(&text, &ids, false, &[]);
        assert_eq!(literal, got.content);
        assert!(got.calls.is_none() && !got.rejected);
    }

    fn prefixes(text: &Synthetic, ids: &[u32], thinking: bool, tools: &[Value]) {
        for stride in [1usize, 2, 7] {
            let mut stream = Stream::init(text, thinking, tools).unwrap();
            let mut n = 0usize;
            loop {
                let want = parse(text, &ids[0..n], thinking, tools);
                let got = stream.extend(text, &ids[0..n]);
                assert_eq!(want.content, got.content);
                assert_eq!(want.reasoning, got.reasoning);
                assert_eq!(want.reasoning_tokens, got.reasoning_tokens);
                assert_eq!(want.rejected, got.rejected);
                assert_eq!(calls_json(&want.calls), calls_json(&got.calls));
                if n == ids.len() {
                    break;
                }
                n = (n + stride).min(ids.len());
            }
        }
    }

    /// Upstream: `kimi_stream_test.zig:26` "Server recovery: Kimi incremental:
    /// every release reply prefix agrees with whole parsing".
    #[test]
    fn server_recovery_kimi_incremental_every_release_reply_prefix_agrees_with_whole_parsing() {
        let text = Synthetic::new();
        let fixture = golden();
        let tools = serde_json::json!([{"type":"function","function":{"name":"lookup"}}]);
        let tools = tools.as_array().unwrap();
        for c in fixture["cases"].as_array().unwrap() {
            let id = c["id"].as_str().unwrap();
            if !matches!(
                id,
                "history-reasoning" | "tool-roundtrip" | "raw-json-tool-argument"
            ) {
                continue;
            }
            let ids = assistant(&text, c);
            prefixes(&text, &ids, true, tools);
            prefixes(&text, &ids, true, &[]);
        }
    }

    /// Upstream: `kimi_stream_test.zig:43` "Server recovery: Kimi incremental:
    /// split Unicode, invalid subparts, repeated channels and malformed controls".
    #[test]
    fn server_recovery_kimi_incremental_split_unicode_invalid_subparts_repeated_channels_and_malformed_controls()
     {
        let text = Synthetic::new();
        let texts = [
            " \u{3000}\u{1f600}\u{e9}\u{fffd}z<|close|>think<|sep|><|open|>response<|sep|>\u{3000}a\u{1f600}b",
            "a<|close|>think<|sep|><|open|>response<|sep|>b<|close|>response<|sep|><|open|>think<|sep|>c",
            "a<|open|>call tool=\"lookup\" index=\"1\"<|sep|>bad<|close|>call<|sep|>",
            "a<|close|>think<|open|>unknown<|sep|>bad<|reserved_token_300|>tail<|end_of_msg|>ignored",
        ];
        for text_bytes in texts {
            let ids = text.encode_mode(text_bytes, true);
            prefixes(&text, &ids, true, &[]);
        }
        let raw_ids = [
            u32::from(b'x'),
            0xf0,
            0x9f,
            0x98,
            0x80,
            0xe0,
            0x80,
            0x80,
            0xed,
            0xa0,
            0x80,
            0xff,
            u32::from(b'y'),
            0xc2,
        ];
        prefixes(&text, &raw_ids, false, &[]);
        // Labelled adaptation: a deterministic 256-byte id stream stands for Zig's
        // `DefaultPrng.init(1234)`; the walk asserts prefix agreement only.
        let mut seed: u64 = 1234;
        let mut ids = Vec::with_capacity(256);
        for _ in 0..256 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ids.push(((seed >> 33) & 0xff) as u32);
        }
        prefixes(&text, &ids, false, &[]);
    }

    /// Upstream: `kimi_stream_test.zig:65` "Server recovery: Kimi incremental:
    /// an id with no bytes hands the reply to the whole parse instead of failing".
    #[test]
    fn server_recovery_kimi_incremental_an_id_with_no_bytes_hands_the_reply_to_the_whole_parse_instead_of_failing()
     {
        let text = Synthetic::new();
        let ids = [u32::from(b'a'), u32::from(b'b'), 1_000_000, u32::from(b'c')];
        assert!(text.token_bytes(ids[2]).is_none());
        let mut stream = Stream::init(&text, false, &[]).unwrap();
        let _ = stream.extend(&text, &ids[0..2]);
        assert!(!stream.fallback);
        let _ = stream.extend(&text, &ids);
        assert!(stream.fallback);
        let _ = parse(&text, &ids, false, &[]);
    }
}
