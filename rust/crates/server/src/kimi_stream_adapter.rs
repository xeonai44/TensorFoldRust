//! Kimi's trusted XTML channels in streamed and finished replies.
//!
//! Host port of `zig/src/server/chat_kimi.zig` (41 lines; `read` `:7`-`:16`,
//! `stream` `:18`-`:40`). The native XTML parser/stream (`kimi_reply.zig`) is
//! concurrent work in `kimi_reply.rs`; this module carries the adapter around
//! it over small host traits so it compiles and is tested without that file.
//!
//! Labelled adaptations:
//!
//! * Upstream's `generation` struct (`g: anytype`) collapses into the owned
//!   [`StreamState`] plus explicit parameters (`chat`, `thinking`, `tools`,
//!   `stops`, `text`, `parser`, emit callback).
//! * `native.parse`/`native.Stream` become the [`KimiParser`] and
//!   [`KimiStream`] traits; both are infallible in this host seam because
//!   upstream's only error is the allocator, which Rust's owned values do not
//!   expose. A future `kimi_reply` adapter implements the traits directly.
//! * `reply_text.Shown`'s append-only decode-buffer pointer fast path is
//!   omitted (Rust owns the shown text); the `startsWith` decision is always
//!   evaluated and produces the same `after`/`set` deltas. The `stable` flag is
//!   still passed through because `chat_kimi` derives it from
//!   `revised`/`fallback`.
//! * `srv.text.decode` becomes [`StreamText`]; `state::Text` and the core
//!   `Tokenizer` implement it over their existing decode.
//! * The chat sink's write error (`error.Closed`) becomes the generic callback
//!   error `E`; upstream's `Cancelled` propagation at that call site is the
//!   route's, not the adapter's.

use crate::native_reply::Result as NativeResult;
use crate::reply_text::{self, Stops, delta_of};
use serde_json::Value;

/// The text operation `chat_kimi` reads: `g.srv.text.decode(ids)`.
pub trait StreamText {
    fn decode(&self, ids: &[u32]) -> String;
}

impl StreamText for crate::state::Text {
    fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids)
    }
}

impl StreamText for tensorfold_core::Tokenizer {
    fn decode(&self, ids: &[u32]) -> String {
        tensorfold_core::Tokenizer::decode(self, ids)
    }
}

/// The incremental XTML reply stream (`kimi_reply.Stream`): `extend` and the
/// `fallback`/`revised` flags `chat_kimi` reads.
pub trait KimiStream {
    /// Advances over the reply prefix and returns the parsed result.
    fn extend(&mut self, text: &dyn StreamText, ids: &[u32]) -> NativeResult;
    /// An id with no bytes: the reply goes to the whole parse.
    fn fallback(&self) -> bool;
    /// The last extend revised a previewed tail.
    fn revised(&self) -> bool;
}

/// The whole-reply XTML parser and incremental stream constructor
/// (`kimi_reply.parse`/`Stream.init`).
pub trait KimiParser {
    /// Parses the reply prefix as the whole-reply path does.
    fn parse(
        &self,
        text: &dyn StreamText,
        ids: &[u32],
        thinking: bool,
        tools: &[Value],
    ) -> NativeResult;
    /// Starts an incremental stream, or None when the text provider lacks the
    /// release controls/`token_bytes`.
    fn init(
        &self,
        text: &dyn StreamText,
        thinking: bool,
        tools: &[Value],
    ) -> Option<Box<dyn KimiStream>>;
}

/// The text a stream has sent: Python's `streamed = visible`, grown by its
/// delta while only it grows.
///
/// Upstream: `reply_text.Shown` (`reply_text.zig:429`-`:453`). The
/// `extends` decision is `startsWith` alone (the pointer fast path is a
/// labelled omission), and a rebuilt text falls back to `afterChars`.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct Shown {
    pub text: String,
    pub chars: usize,
    extends: bool,
}

impl Shown {
    /// Python's `now[len(shown):]`; `stable` is accepted for the upstream
    /// signature (`chat_kimi` passes `!revised && !fallback`).
    pub fn after<'a>(&mut self, now: &'a str, _stable: bool) -> &'a str {
        self.extends = now.starts_with(&self.text);
        if !self.extends {
            return reply_text::after_chars(now, self.chars);
        }
        &now[self.text.len()..]
    }

    /// Records `now` after `delta`: append when the text only grew, replace
    /// when it was rebuilt.
    pub fn set(&mut self, now: &str, delta: &str) {
        if self.extends {
            self.text.push_str(delta);
            self.chars += reply_text::char_count(delta);
        } else {
            self.text.clear();
            self.text.push_str(now);
            self.chars = reply_text::char_count(now);
        }
    }
}

/// The generation fields `chat_kimi` carries across rounds.
pub struct StreamState {
    /// The request's end tokens (`g.srv.eos`), stripped from `collected`.
    pub eos: Vec<u32>,
    /// The reply's committed tokens so far (`g.collected`).
    pub collected: Vec<u32>,
    kimi: Option<Box<dyn KimiStream>>,
    /// The content streamed so far (`g.streamed`).
    pub streamed: Shown,
    /// The reasoning streamed so far (`g.streamed_reasoning`).
    pub streamed_reasoning: Shown,
}

impl StreamState {
    /// An empty state with the model's end tokens.
    #[must_use]
    pub fn new(eos: Vec<u32>) -> StreamState {
        StreamState {
            eos,
            collected: Vec::new(),
            kimi: None,
            streamed: Shown::default(),
            streamed_reasoning: Shown::default(),
        }
    }

    /// Whether the incremental native stream has been created.
    #[must_use]
    pub fn has_stream(&self) -> bool {
        self.kimi.is_some()
    }
}

/// `chat_kimi.read` (`:7`-`:16`): parse a reply from its tokens when chat is
/// on, else decode the raw text; hide stop-string tails, and clear any calls
/// when the raw decoded text matched a stop string.
#[must_use]
#[allow(clippy::too_many_arguments)] // upstream's `g` fields are explicit here
pub fn read(
    text: &dyn StreamText,
    parser: &dyn KimiParser,
    chat: bool,
    stops: &Stops<'_>,
    thinking: bool,
    tools: &[Value],
    ids: &[u32],
    finished: bool,
) -> NativeResult {
    let mut result = if chat {
        parser.parse(text, ids, thinking, tools)
    } else {
        NativeResult {
            content: text.decode(ids),
            reasoning: String::new(),
            calls: None,
            reasoning_tokens: 0,
            ..NativeResult::default()
        }
    };
    result.content = stops.visible(&result.content, !finished).to_owned();
    result.reasoning = stops.visible(&result.reasoning, !finished).to_owned();
    if !stops.strings.is_empty() {
        let raw = text.decode(ids);
        if stops.matched(&raw).is_some() {
            result.calls = None;
        }
    }
    result
}

/// `chat_kimi.stream` (`:18`-`:40`): emit the new reasoning and content
/// deltas from the incremental XTML stream, falling back to whole parsing when
/// the stream needs it. Calls are not streamed; they wait for the finished
/// parse.
///
/// # Errors
/// The emit callback's error (upstream's closed sink).
#[allow(clippy::too_many_arguments)] // upstream's `g` fields are explicit here
pub fn stream<E, F>(
    state: &mut StreamState,
    text: &dyn StreamText,
    parser: &dyn KimiParser,
    chat: bool,
    stops: &Stops<'_>,
    thinking: bool,
    tools: &[Value],
    mut emit: F,
) -> Result<(), E>
where
    F: FnMut(Value) -> Result<(), E>,
{
    let StreamState {
        eos,
        collected,
        kimi,
        streamed,
        streamed_reasoning,
    } = state;
    let ids = reply_text::strip_trailing(collected, eos);
    if chat && kimi.is_none() {
        *kimi = parser.init(text, thinking, tools);
    }
    let parsed = if chat {
        if let Some(native) = kimi.as_mut() {
            let parsed = native.extend(text, ids);
            Some((parsed, native.fallback()))
        } else {
            None
        }
    } else {
        None
    };
    let result = match parsed {
        Some((mut parsed, false)) => {
            parsed.content = stops.visible(&parsed.content, true).to_owned();
            parsed.reasoning = stops.visible(&parsed.reasoning, true).to_owned();
            parsed
        }
        _ => read(text, parser, chat, stops, thinking, tools, ids, false),
    };
    let stable = kimi
        .as_ref()
        .is_some_and(|native| !native.revised() && !native.fallback());
    let thought = reply_text::py_strip(&result.reasoning);
    let reason = streamed_reasoning.after(thought, stable);
    if !reason.is_empty() {
        streamed_reasoning.set(thought, reason);
        emit(delta_of("reasoning_content", reason))?;
    }
    let delta = streamed.after(&result.content, stable);
    if !delta.is_empty() {
        streamed.set(&result.content, delta);
        emit(Value::String(delta.to_owned()))?;
    }
    // Calls wait for the finished native parse; later malformed controls cannot
    // retract an executed call.
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// ASCII byte ids decode to their characters; anything else is '?'.
    struct ByteText;

    impl StreamText for ByteText {
        fn decode(&self, ids: &[u32]) -> String {
            ids.iter()
                .map(|&id| u8::try_from(id).map_or('?', char::from))
                .collect()
        }
    }

    #[derive(Clone, Default)]
    struct Step {
        result: NativeResult,
        fallback: bool,
        revised: bool,
    }

    struct ScriptStream {
        steps: Vec<Step>,
        at: usize,
        fallback: bool,
        revised: bool,
    }

    impl KimiStream for ScriptStream {
        fn extend(&mut self, _text: &dyn StreamText, _ids: &[u32]) -> NativeResult {
            let step = self
                .steps
                .get(self.at)
                .or_else(|| self.steps.last())
                .cloned()
                .unwrap_or_default();
            self.at += 1;
            self.fallback = step.fallback;
            self.revised = step.revised;
            step.result
        }

        fn fallback(&self) -> bool {
            self.fallback
        }

        fn revised(&self) -> bool {
            self.revised
        }
    }

    struct ScriptParser {
        whole: NativeResult,
        steps: Vec<Step>,
        parse_calls: Cell<usize>,
        init_calls: Cell<usize>,
        has_stream: bool,
    }

    impl ScriptParser {
        fn new(whole: NativeResult) -> ScriptParser {
            ScriptParser {
                whole,
                steps: Vec::new(),
                parse_calls: Cell::new(0),
                init_calls: Cell::new(0),
                has_stream: false,
            }
        }

        fn with_steps(whole: NativeResult, steps: Vec<Step>) -> ScriptParser {
            ScriptParser {
                steps,
                has_stream: true,
                ..ScriptParser::new(whole)
            }
        }
    }

    impl KimiParser for ScriptParser {
        fn parse(
            &self,
            _text: &dyn StreamText,
            _ids: &[u32],
            _thinking: bool,
            _tools: &[Value],
        ) -> NativeResult {
            self.parse_calls.set(self.parse_calls.get() + 1);
            self.whole.clone()
        }

        fn init(
            &self,
            _text: &dyn StreamText,
            _thinking: bool,
            _tools: &[Value],
        ) -> Option<Box<dyn KimiStream>> {
            self.init_calls.set(self.init_calls.get() + 1);
            self.has_stream.then(|| {
                Box::new(ScriptStream {
                    steps: self.steps.clone(),
                    at: 0,
                    fallback: false,
                    revised: false,
                }) as Box<dyn KimiStream>
            })
        }
    }

    const EMPTY_TOOLS: [Value; 0] = [];

    fn result(content: &str, reasoning: &str, calls: Option<Vec<Value>>) -> NativeResult {
        NativeResult {
            content: content.to_owned(),
            reasoning: reasoning.to_owned(),
            calls,
            ..NativeResult::default()
        }
    }

    /// Port-added (upstream `chat_kimi.zig` has no inline test): chat `read`
    /// hides stop tails from content and reasoning and clears calls when the
    /// raw decoded text matched a stop; without chat it decodes the raw text
    /// and never parses.
    #[test]
    fn read_hides_stops_and_clears_calls_only_when_the_raw_text_matched() {
        let parser = ScriptParser::new(result(
            "reply END tail",
            "why END more",
            Some(vec![serde_json::json!({"id": 1})]),
        ));
        let stops = Stops { strings: &["END"] };
        // ByteText decodes [114, 69, 78, 68] as "rEND", which matches END.
        let raw_with_stop = [114u32, 69, 78, 68];
        let out = read(
            &ByteText,
            &parser,
            true,
            &stops,
            true,
            &EMPTY_TOOLS,
            &raw_with_stop,
            false,
        );
        assert_eq!(out.content, "reply ");
        assert_eq!(out.reasoning, "why ");
        assert!(out.calls.is_none(), "matched stop clears calls");
        assert_eq!(parser.parse_calls.get(), 1);

        // Raw text has no stop match: the stop-cut content stays cut, but the
        // calls survive because only the raw decoded text's match clears them.
        let raw_no_stop = [97u32, 98];
        let out = read(
            &ByteText,
            &parser,
            true,
            &stops,
            true,
            &EMPTY_TOOLS,
            &raw_no_stop,
            true,
        );
        assert_eq!(out.content, "reply ");
        assert_eq!(out.reasoning, "why ");
        assert_eq!(out.calls.as_ref().map(Vec::len), Some(1));
        assert_eq!(parser.parse_calls.get(), 2);

        // Non-chat raw completion: raw decode, no parser call, stop still hides.
        let out = read(
            &ByteText,
            &parser,
            false,
            &stops,
            true,
            &EMPTY_TOOLS,
            &raw_with_stop,
            true,
        );
        assert_eq!(out.content, "r");
        assert!(out.reasoning.is_empty());
        assert!(out.calls.is_none());
        assert_eq!(parser.parse_calls.get(), 2);
    }

    /// Port-added: streaming emits reasoning deltas stripped by `pyStrip` and
    /// content deltas as chunks grow; calls never stream, and trailing EOS
    /// tokens are stripped before the parser sees the prefix.
    #[test]
    fn stream_emits_reasoning_and_content_deltas_and_never_streams_calls() {
        let parser = ScriptParser::with_steps(
            result("", "", None),
            vec![
                Step {
                    result: NativeResult {
                        content: "Hel".into(),
                        reasoning: " think ".into(),
                        calls: Some(vec![serde_json::json!({"id": 1})]),
                        reasoning_tokens: 3,
                        ..NativeResult::default()
                    },
                    fallback: false,
                    revised: false,
                },
                Step {
                    result: NativeResult {
                        content: "Hello".into(),
                        reasoning: " think more ".into(),
                        calls: Some(vec![serde_json::json!({"id": 2})]),
                        reasoning_tokens: 4,
                        ..NativeResult::default()
                    },
                    fallback: false,
                    revised: false,
                },
            ],
        );
        let mut state = StreamState::new(vec![999]);
        state.collected = vec![104, 105, 108, 108, 111, 999];
        let stops = Stops { strings: &[] };
        let mut emitted: Vec<Value> = Vec::new();
        let mut sink = |delta: Value| -> Result<(), ()> {
            emitted.push(delta);
            Ok(())
        };
        stream(
            &mut state,
            &ByteText,
            &parser,
            true,
            &stops,
            true,
            &EMPTY_TOOLS,
            &mut sink,
        )
        .unwrap();
        stream(
            &mut state,
            &ByteText,
            &parser,
            true,
            &stops,
            true,
            &EMPTY_TOOLS,
            &mut sink,
        )
        .unwrap();
        assert_eq!(
            emitted,
            vec![
                serde_json::json!({"reasoning_content": "think"}),
                Value::String("Hel".into()),
                serde_json::json!({"reasoning_content": " more"}),
                Value::String("lo".into()),
            ]
        );
        assert_eq!(state.streamed.text, "Hello");
        assert_eq!(state.streamed_reasoning.text, "think more");
        assert!(state.has_stream());
        assert_eq!(parser.init_calls.get(), 1);
        assert_eq!(parser.parse_calls.get(), 0);
        assert_eq!(state.collected, vec![104, 105, 108, 108, 111, 999]);
    }

    /// Port-added: a fallback step hands the whole prefix to `read` for the
    /// same round and streams nothing the adapter's hidden state already sent.
    #[test]
    fn stream_falls_back_to_whole_parse_and_reads_unparsed_when_chat_is_off() {
        let parser = ScriptParser::with_steps(
            result("whole fallback", "", None),
            vec![Step {
                result: result("partial hidden", "", None),
                fallback: true,
                revised: false,
            }],
        );
        let mut state = StreamState::new(Vec::new());
        state.collected = vec![97, 98];
        let stops = Stops { strings: &[] };
        let mut emitted: Vec<Value> = Vec::new();
        let mut sink = |delta: Value| -> Result<(), ()> {
            emitted.push(delta);
            Ok(())
        };
        stream(
            &mut state,
            &ByteText,
            &parser,
            true,
            &stops,
            false,
            &EMPTY_TOOLS,
            &mut sink,
        )
        .unwrap();
        assert_eq!(emitted, vec![Value::String("whole fallback".into())]);
        assert_eq!(parser.parse_calls.get(), 1);
        assert_eq!(parser.init_calls.get(), 1);

        // Chat off: no stream init, raw decode emitted, parser untouched.
        let raw_parser = ScriptParser::with_steps(result("ignored", "", None), Vec::new());
        let mut raw_state = StreamState::new(vec![99]);
        raw_state.collected = vec![97, 98, 99];
        let mut raw_emitted: Vec<Value> = Vec::new();
        stream(
            &mut raw_state,
            &ByteText,
            &raw_parser,
            false,
            &stops,
            false,
            &EMPTY_TOOLS,
            |delta| -> Result<(), ()> {
                raw_emitted.push(delta);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(raw_emitted, vec![Value::String("ab".into())]);
        assert_eq!(raw_parser.init_calls.get(), 0);
        assert_eq!(raw_parser.parse_calls.get(), 0);
        assert!(!raw_state.has_stream());
    }

    /// Port-added: `Shown` grows by delta when the text extends it and falls
    /// back to the character count when visible text is rebuilt.
    #[test]
    fn shown_tracks_growth_and_character_count_rebuilds() {
        let mut shown = Shown::default();
        assert_eq!(shown.after("abc", true), "abc");
        shown.set("abc", "abc");
        assert_eq!(shown.text, "abc");
        assert_eq!(shown.chars, 3);

        assert_eq!(shown.after("abcdef", true), "def");
        shown.set("abcdef", "def");
        assert_eq!(shown.text, "abcdef");
        assert_eq!(shown.chars, 6);

        // Rebuilt text: Python's now[len(shown):], sliced by characters.
        // 7 characters against 6 shown leaves the final character as delta, and
        // the non-extending set replaces the shown text with the rebuilt one.
        assert_eq!(shown.after("éé!more", false), "e");
        shown.set("éé!more", "e");
        assert_eq!(shown.text, "éé!more");
        assert_eq!(shown.chars, 7);
        // The rebuilt text then extends normally on the next round.
        assert_eq!(shown.after("éé!more!", true), "!");
    }
}
