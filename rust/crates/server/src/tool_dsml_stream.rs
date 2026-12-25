//! DSML invokes as written: a call goes out at its invoke name, then its
//! values' JSON bytes as they arrive.
//!
//! Port of `zig/src/server/tool_dsml_stream.zig` (232 lines). The Zig
//! `anytype` streamer becomes [`crate::tool_stream::Streamer`]; the DSML state
//! is owned by the Streamer and resumed from the reply text each feed.

use crate::json_write::{self, Options};
use crate::reply_text::{self, py_strip, space_at};
use crate::tool_dsml::{self, Spelling};
use crate::tool_params;
use crate::tool_stream::Streamer;
use serde_json::Value;

const STRING_FLAG: &str = "\" string=\"true\">";
const JSON_FLAG: &str = "\" string=\"false\">";

/// What the Streamer does after the DSML state machine ran: go on, wait for
/// text, or parse the block at its closer.
///
/// Upstream: `Next` (tool_dsml_stream.zig:12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    More,
    Wait,
    Rejected,
    Invalid,
    Outside,
}

/// A DSML block's place: between invokes, in a name, between parameters, in a
/// key, or in a value.
///
/// Upstream: `Stage` (tool_dsml_stream.zig:15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Invokes,
    Name,
    Params,
    Key,
    Value,
}

/// The DSML block the Streamer is inside; every index is into the reply text,
/// resumed and never rescanned.
///
/// Upstream: `Dsml` (tool_dsml_stream.zig:18).
#[derive(Clone, Copy, Debug)]
pub struct Dsml {
    pub sp: &'static Spelling,
    /// the block opener's first byte
    pub start: usize,
    pub stage: Stage,
    /// where the stage's reading resumes
    pub at: usize,
    /// the open name's, key's or value's first byte
    pub from: usize,
    /// the block's headers that went out
    pub sent: usize,
    /// the open value is JSON (`string="false"`)
    pub typed: bool,
    /// the open value's next byte to send
    pub value_sent: usize,
    /// deltas belonging to earlier blocks stay if this one is invalid
    pub output_start: usize,
    pub index_start: i64,
    pub streamed_start: bool,
}

impl Default for Dsml {
    fn default() -> Self {
        Dsml {
            sp: &tool_dsml::SPELLINGS_TABLE[0],
            start: 0,
            stage: Stage::Invokes,
            at: 0,
            from: 0,
            sent: 0,
            typed: false,
            value_sent: 0,
            output_start: 0,
            index_start: -1,
            streamed_start: false,
        }
    }
}

/// The reply's `text` so far: the deltas the open DSML block adds, and what
/// the Streamer should do next.
///
/// Upstream: `feed` (tool_dsml_stream.zig:37).
pub fn feed(s: &mut Streamer, text: &str, out: &mut Vec<Value>) -> Next {
    loop {
        let next = match s.dsml.stage {
            Stage::Invokes => invokes(s, text),
            Stage::Name => name(s, text, out),
            Stage::Params => params(s, text, out),
            Stage::Key => key(s, text, out),
            Stage::Value => value(s, text, out),
        };
        if next != Next::More {
            return next;
        }
    }
}

/// The cut the reply's end left inside a streamed value: the bytes held back
/// for a closer that never came.
///
/// Upstream: `cut` (tool_dsml_stream.zig:51).
pub fn cut(s: &mut Streamer, text: &str, out: &mut Vec<Value>) {
    if s.dsml.stage != Stage::Value {
        return;
    }
    let from = s.dsml.from.min(text.len());
    let end = text.len() - closer_tail(&text[from..], s.dsml.sp);
    send_value(s, text, end, out);
    if s.dsml.typed {
        let buffer = std::mem::take(&mut s.buffer);
        out.push(s.args(&buffer));
        s.buffer = buffer;
    }
    s.pos = end;
}

/// Between invokes: the next whole invoke opener, or the block's closer once
/// it made a call.
fn invokes(s: &mut Streamer, text: &str) -> Next {
    let i = match word(text, &mut s.dsml.at) {
        Some(i) => i,
        None => return Next::Wait,
    };
    let sp = s.dsml.sp;
    let open = tag_at(text, i, sp.invoke_open);
    let close = tag_at(text, i, sp.close);
    if open == Tag::Whole {
        let d = &mut s.dsml;
        d.from = i + sp.invoke_open.len();
        d.at = d.from;
        d.stage = Stage::Name;
        return Next::More;
    }
    if close == Tag::Whole {
        if s.dsml.sent == 0 {
            return Next::Rejected; // a block without a call
        }
        let d = &mut s.dsml;
        d.at = i + sp.close.len();
        s.pos = d.at;
        s.searched = s.pos;
        s.state = crate::tool_stream::State::Outside;
        return Next::Outside;
    }
    if open == Tag::Part || close == Tag::Part {
        Next::Wait
    } else {
        Next::Rejected
    }
}

/// An invoke's name: the bytes to the first quote, then `>`; an offered name
/// sends its header.
fn name(s: &mut Streamer, text: &str, out: &mut Vec<Value>) -> Next {
    let (from, at0, sp) = (s.dsml.from, s.dsml.at, s.dsml.sp);
    let q = text[at0.min(text.len())..].find('"').map(|n| n + at0);
    if has(text, from, at0, q.unwrap_or(text.len()), sp.close) {
        return Next::Rejected; // the block closed in the name
    }
    let Some(at) = q else {
        s.dsml.at = text.len();
        return Next::Wait;
    };
    s.dsml.at = at;
    if at + 1 >= text.len() {
        return Next::Wait;
    }
    if text.as_bytes()[at + 1] != b'>' {
        return Next::Rejected;
    }
    let written = py_strip(&text[from..at]);
    let Some(known) = s.known.get(&written.to_ascii_lowercase()).cloned() else {
        return Next::Rejected;
    };
    s.begin(&known, out);
    let d = &mut s.dsml;
    d.sent += 1;
    d.at = at + 2;
    d.stage = Stage::Params;
    Next::More
}

/// Between parameters: the next whole parameter opener, or the invoke's
/// closer.
fn params(s: &mut Streamer, text: &str, out: &mut Vec<Value>) -> Next {
    let i = match word(text, &mut s.dsml.at) {
        Some(i) => i,
        None => return Next::Wait,
    };
    let sp = s.dsml.sp;
    let param = tag_at(text, i, sp.param_open);
    let close = tag_at(text, i, sp.invoke_close);
    if param == Tag::Whole {
        let d = &mut s.dsml;
        d.from = i + sp.param_open.len();
        d.at = d.from;
        d.stage = Stage::Key;
        return Next::More;
    }
    if close == Tag::Whole {
        let piece = if s.args_open { "}" } else { "{}" };
        send(s, out, piece);
        let d = &mut s.dsml;
        d.at = i + sp.invoke_close.len();
        d.stage = Stage::Invokes;
        return Next::More;
    }
    if param == Tag::Part || close == Tag::Part {
        Next::Wait
    } else {
        Next::Rejected
    }
}

/// A parameter's key: the bytes to the first quote, then its `string` flag;
/// its JSON key goes out.
fn key(s: &mut Streamer, text: &str, out: &mut Vec<Value>) -> Next {
    let (from, at0, sp) = (s.dsml.from, s.dsml.at, s.dsml.sp);
    let q = text[at0.min(text.len())..].find('"').map(|n| n + at0);
    let end = q.unwrap_or(text.len());
    if has(text, from, at0, end, sp.invoke_close) || has(text, from, at0, end, sp.close) {
        return Next::Rejected;
    }
    let Some(at) = q else {
        s.dsml.at = text.len();
        return Next::Wait;
    };
    s.dsml.at = at;
    let flag = &text[at..];
    let typed = flag.starts_with(JSON_FLAG);
    if !typed && !flag.starts_with(STRING_FLAG) {
        return if STRING_FLAG.starts_with(flag) || JSON_FLAG.starts_with(flag) {
            Next::Wait
        } else {
            Next::Rejected
        };
    }
    let quoted = serde_json::to_string(&text[from..at]).unwrap_or_default();
    let fragment = format!(
        "{}{quoted}{}",
        if s.args_open { "," } else { "{" },
        if typed { ":" } else { ":\"" }
    );
    send(s, out, &fragment);
    let flag_len = if typed { JSON_FLAG.len() } else { STRING_FLAG.len() };
    let d = &mut s.dsml;
    s.args_open = true;
    d.typed = typed;
    d.from = at + flag_len;
    d.at = d.from;
    d.value_sent = d.from;
    s.buffer.clear();
    d.stage = Stage::Value;
    Next::More
}

/// A parameter's value: a string's JSON bytes as they arrive, or a JSON value
/// whole at its closer.
fn value(s: &mut Streamer, text: &str, out: &mut Vec<Value>) -> Next {
    let (from0, at0, sp) = (s.dsml.from, s.dsml.at, s.dsml.sp);
    let from = from0.max(at0.saturating_sub(longest(sp) - 1));
    let end = reply_text::find_tag(text, from, sp.param_close);
    let before = end.unwrap_or(text.len());
    // the invoke or the block closing before the parameter does: tool_dsml rejects it
    if has(text, from, from, before, sp.invoke_close) || has(text, from, from, before, sp.close) {
        return Next::Rejected;
    }
    let Some(e) = end else {
        let start = from0.min(text.len());
        let tail = closer_tail(&text[start..], sp);
        let cut_at = text.len() - tail;
        send_value(s, text, cut_at, out);
        s.dsml.at = text.len();
        return Next::Wait;
    };
    send_value(s, text, e, out);
    if s.dsml.typed {
        let Some(v) = tool_dsml::parse_json_value(&s.buffer) else {
            return Next::Rejected;
        };
        if !tool_params::finite_json(&s.buffer) || !tool_params::finite_decoded(&v) {
            return Next::Invalid;
        }
        let spelled = json_write::dumps_with(
            &v,
            &Options {
                ascii: false,
                compact: true,
            },
        );
        send(s, out, &spelled);
    } else {
        send(s, out, "\"");
    }
    let d = &mut s.dsml;
    d.at = e + sp.param_close.len();
    d.stage = Stage::Params;
    Next::More
}

/// An arguments piece: out under the invoke's header, which went out before
/// any key or value wrote one.
fn send(s: &mut Streamer, out: &mut Vec<Value>, piece: &str) {
    let delta = s.args(piece);
    out.push(delta);
}

/// The value's bytes from `value_sent` to `end`: escaped into the arguments,
/// or into the buffer JSON decodes.
fn send_value(s: &mut Streamer, text: &str, end: usize, out: &mut Vec<Value>) {
    let sent = s.dsml.value_sent;
    if end <= sent {
        return;
    }
    let piece = &text[sent..end];
    if s.dsml.typed {
        s.buffer.push_str(piece);
    } else {
        let escaped = s.esc(piece);
        let delta = s.args(&escaped);
        out.push(delta);
    }
    s.dsml.value_sent = end;
}

/// The first byte at or after `at` that is not whitespace, `at` moved to it;
/// None while none is whole yet.
fn word(text: &str, at: &mut usize) -> Option<usize> {
    let mut i = *at;
    while i < text.len() {
        let n = space_at(text, i);
        if n > 0 {
            i += n;
            continue;
        }
        let b = text.as_bytes()[i];
        let full = if b < 0x80 {
            1
        } else {
            std::str::from_utf8(&text.as_bytes()[i..])
                .ok()
                .and_then(|r| r.chars().next())
                .map_or(1, |c| c.len_utf8())
        };
        *at = i;
        return if i + full > text.len() { None } else { Some(i) };
    }
    *at = i;
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tag {
    Whole,
    Part,
    No,
}

/// Whether `text` at `i` is `tag` whole, all of the text so far is its start,
/// or neither.
fn tag_at(text: &str, i: usize, tag: &str) -> Tag {
    let rest = &text[i..];
    if rest.starts_with(tag) {
        return Tag::Whole;
    }
    if rest.len() < tag.len() && tag.starts_with(rest) {
        Tag::Part
    } else {
        Tag::No
    }
}

/// Whether `tag` lies whole in `text[from..end]`, searched from `at` back by
/// its length.
fn has(text: &str, from: usize, at: usize, end: usize, tag: &str) -> bool {
    let lo = from.max(at.saturating_sub(tag.len().saturating_sub(1)));
    lo < end && reply_text::find_tag(text, lo, tag).is_some_and(|found| found < end)
}

/// The longest closer a value watches for.
fn longest(sp: &Spelling) -> usize {
    sp.param_close
        .len()
        .max(sp.invoke_close.len())
        .max(sp.close.len())
}

/// How many bytes at the end of a value could begin one of the closers it
/// watches for.
fn closer_tail(written: &str, sp: &Spelling) -> usize {
    let mut tail: usize = 0;
    for tag in [sp.param_close, sp.invoke_close, sp.close] {
        tail = tail.max(reply_text::partial_tag(written, tag));
    }
    tail
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_stream::Streamer;
    use serde_json::Value;

    /// The tools these cases offer. Upstream: `tools_text`
    /// (tool_dsml_stream_test.zig:12).
    pub const TOOLS_TEXT: &str = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"},\"tags\":{\"type\":\"array\"}}}}},{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}}}]";

    fn tools() -> Vec<Value> {
        serde_json::from_str(TOOLS_TEXT).expect("test tools")
    }

    /// One invoke of `name` in spelling `sp`, a newline after each tag as
    /// DeepSeek writes them. Upstream: `invoke` (tool_dsml_stream_test.zig:25).
    fn invoke(sp: &Spelling, name: &str, params: &[(&str, bool, &str)]) -> String {
        let mut out = format!("{}{name}\">\n", sp.invoke_open);
        for (key, string, value) in params {
            out.push_str(&format!(
                "{}{key}\" string=\"{}\">{value}{}\n",
                sp.param_open,
                if *string { "true" } else { "false" },
                sp.param_close
            ));
        }
        out.push_str(sp.invoke_close);
        out
    }

    /// A block of `invokes` in spelling `sp`. Upstream: `block`
    /// (tool_dsml_stream_test.zig:34).
    fn block(sp: &Spelling, invokes: &[String]) -> String {
        format!("{}\n{}\n{}", sp.open, invokes.join("\n"), sp.close)
    }

    /// The deltas a streamer sends while the reply grows through `pieces`.
    fn streamed(tools: &[Value], pieces: &[&str]) -> Vec<Value> {
        let mut s = Streamer::new(tools);
        let mut out = Vec::new();
        for p in pieces {
            s.feed(p, &mut out);
        }
        out
    }

    /// Every valid UTF-8 prefix end in `text` (for ASCII, every byte).
    fn boundaries(text: &str) -> Vec<usize> {
        let mut out: Vec<usize> = text.char_indices().map(|(i, c)| i + c.len_utf8()).collect();
        out.insert(0, 0);
        out
    }

    /// The deltas of a reply fed one more character at a time (upstream
    /// feeds raw bytes; Rust `&str` prefixes stop at char boundaries).
    fn bytewise(tools: &[Value], text: &str) -> Vec<Value> {
        let mut s = Streamer::new(tools);
        let mut out = Vec::new();
        for n in boundaries(text).into_iter().skip(1) {
            s.feed(&text[..n], &mut out);
        }
        out
    }

    /// The arguments a client joins from streamed deltas.
    fn joined(deltas: &[Value]) -> String {
        let mut out = String::new();
        for d in deltas {
            for one in d["tool_calls"].as_array().into_iter().flatten() {
                out.push_str(one["function"]["arguments"].as_str().unwrap_or(""));
            }
        }
        out
    }

    /// The names the stream's headers carry, joined by spaces.
    fn names(deltas: &[Value]) -> String {
        let mut out = String::new();
        for d in deltas {
            for one in d["tool_calls"].as_array().into_iter().flatten() {
                if one.get("id").is_some() {
                    out.push_str(one["function"]["name"].as_str().unwrap_or(""));
                    out.push(' ');
                }
            }
        }
        out
    }

    /// The whole reply's calls: their joined arguments and their names.
    fn whole(tools: &[Value], text: &str) -> (String, String) {
        let Some(calls) = crate::tool_parse::parse(text, tools, None).calls else {
            return (String::new(), String::new());
        };
        let mut args = String::new();
        let mut called = String::new();
        for c in calls {
            args.push_str(c["function"]["arguments"].as_str().unwrap_or(""));
            called.push_str(c["function"]["name"].as_str().unwrap_or(""));
            called.push(' ');
        }
        (args, called)
    }

    /// Upstream: `tool_dsml_stream_test.zig:83  test "a DSML call's two
    /// thousand byte value streams while it is written, in every spelling,
    /// and joins as the whole's"`.
    #[test]
    fn a_dsml_calls_two_thousand_byte_value_streams_while_written_in_every_spelling() {
        let tools = tools();
        let template = "abcdefghij klmnopqrstuvwxyz\n";
        let value: String = (0..2000).map(|i| template.as_bytes()[i % 28] as char).collect();
        for sp in &crate::tool_dsml::SPELLINGS_TABLE {
            let text = block(
                sp,
                &[invoke(
                    sp,
                    "write_file",
                    &[("path", true, "notes.txt"), ("content", true, &value)],
                )],
            );
            let closer = text.rfind(sp.param_close).unwrap();
            let mut s = Streamer::new(&tools);
            let mut out = Vec::new();
            let mut early = 0usize;
            let ends = boundaries(&text);
            let mut idx = 3usize;
            while idx < ends.len() {
                let at = ends[idx];
                s.feed(&text[..at], &mut out);
                if at < closer {
                    early = out.len();
                }
                idx += 3;
            }
            s.feed(&text, &mut out);
            assert_eq!(names(&out), "write_file ");
            assert!(out.len() > 100);
            assert!(early > 100);
            assert_eq!(joined(&out), whole(&tools, &text).0);
            assert!(!s.open());
        }
    }

    /// Upstream: `tool_dsml_stream_test.zig:109  test "DSML calls stream the
    /// whole reply's arguments at every byte boundary"`.
    #[test]
    fn dsml_calls_stream_the_whole_replys_arguments_at_every_byte_boundary() {
        let tools = tools();
        for sp in &crate::tool_dsml::SPELLINGS_TABLE {
            let texts = vec![
                block(
                    sp,
                    &[invoke(
                        sp,
                        "lookup",
                        &[
                            ("q", true, "héllo < 2 \"fast\" \\ \u{1}\n😀"),
                            ("n", false, "3"),
                        ],
                    )],
                ),
                block(
                    sp,
                    &[invoke(
                        sp,
                        " LOOKUP ",
                        &[
                            ("tags", false, "[\"a\", \"b\"]"),
                            ("obj", false, " {\"k\": 1, \"j\": [1, 2.50, 1e400]} "),
                            (
                                "q",
                                true,
                                "</\u{ff5c}DSML\u{ff5c} par </\u{ff5c}DSML\u{ff5c}invo <\u{ff5c}DSML\u{ff5c} invoke name=\"x\"> </tool_call>",
                            ),
                        ],
                    )],
                ),
                block(
                    sp,
                    &[
                        invoke(
                            sp,
                            "write_file",
                            &[("kéy", true, ""), ("content", true, "x")],
                        ),
                        invoke(sp, "lookup", &[]),
                    ],
                )
                .replace('\n', "\n\u{3000} \t"),
                block(
                    sp,
                    &[invoke(sp, "lookup", &[("q", true, "only")])],
                ),
            ];
            for text in texts {
                let (want_args, want_names) = whole(&tools, &text);
                assert!(!want_names.is_empty(), "{text}");
                let one = bytewise(&tools, &text);
                assert_eq!(names(&one), want_names);
                assert_eq!(joined(&one), want_args);
                for boundary in boundaries(&text) {
                    let pieces = streamed(&tools, &[&text[..boundary], &text]);
                    assert_eq!(names(&pieces), want_names, "{boundary}");
                    assert_eq!(joined(&pieces), want_args, "{boundary}");
                }
            }
        }
    }

    fn rng_next(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn pick<'a>(state: &mut u64, items: &'a [&'a str]) -> &'a str {
        items[(rng_next(state) as usize) % items.len()]
    }

    /// Upstream: `tool_dsml_stream_test.zig:147  test "seeded DSML blocks
    /// stream every call before their closer and join as the whole reply's"`.
    #[test]
    fn seeded_dsml_blocks_stream_every_call_before_their_closer_and_join_as_the_wholes() {
        let mut state: u64 = 0x1975d5;
        let gaps = ["", " ", "\n", "\t\n", "\u{3000}", "\u{a0}"];
        let pieces = [
            "a", " ", "\n", "\"", "\\", "<", ">", "é", "😀", "\u{ff5c}", "</", "</\u{ff5c}DSML\u{ff5c}",
            "<tool_call>", "\u{1}", "\t", "}",
        ];
        let typed = [
            "3",
            "-0.5",
            "true",
            "null",
            "[1, 2]",
            "{\"a\": [1, {\"b\": null}]}",
            "\"s\\u00e9\"",
            " 7 ",
            "1E3",
            "[]",
            "{}",
        ];
        let keys = ["q", "n", "path", "content", "ké", " a b "];
        let called = ["lookup", "LOOKUP", " write_file "];
        let mut valid = 0usize;
        for _ in 0..400 {
            let tools = tools();
            let sp = &crate::tool_dsml::SPELLINGS_TABLE
                [(rng_next(&mut state) as usize) % crate::tool_dsml::SPELLINGS_TABLE.len()];
            let mut text = String::from(sp.open);
            for _ in 0..1 + (rng_next(&mut state) % 3) {
                text.push_str(pick(&mut state, &gaps));
                text.push_str(sp.invoke_open);
                text.push_str(pick(&mut state, &called));
                text.push_str("\">");
                let first_key = (rng_next(&mut state) as usize) % keys.len();
                for k in 0..rng_next(&mut state) % 4 {
                    let string = rng_next(&mut state) % 2 == 0;
                    text.push_str(pick(&mut state, &gaps));
                    text.push_str(sp.param_open);
                    text.push_str(keys[(first_key + k as usize) % keys.len()]);
                    text.push_str(if string {
                        "\" string=\"true\">"
                    } else {
                        "\" string=\"false\">"
                    });
                    if string {
                        for _ in 0..rng_next(&mut state) % 12 {
                            text.push_str(pick(&mut state, &pieces));
                        }
                    } else {
                        text.push_str(pick(&mut state, &typed));
                    }
                    text.push_str(sp.param_close);
                }
                text.push_str(pick(&mut state, &gaps));
                text.push_str(sp.invoke_close);
            }
            text.push_str(pick(&mut state, &gaps));
            let before_close = text.len();
            text.push_str(sp.close);
            let (want_args, want_names) = whole(&tools, &text);
            if want_names.is_empty() {
                continue;
            }
            valid += 1;
            let early = streamed(&tools, &[&text[..before_close]]);
            assert_eq!(names(&early), want_names);
            assert_eq!(joined(&early), want_args);
            let mut s = Streamer::new(&tools);
            let mut out = Vec::new();
            let ends = boundaries(&text);
            let mut at = 0usize;
            while at < text.len() {
                let target = (at + 1 + (rng_next(&mut state) as usize) % 9).min(text.len());
                at = *ends.iter().find(|&&b| b >= target).unwrap_or(&text.len());
                s.feed(&text[..at], &mut out);
            }
            assert_eq!(names(&out), want_names);
            assert_eq!(joined(&out), want_args);
            assert!(s.state == crate::tool_stream::State::Outside);
        }
        assert!(valid > 360);
    }

    /// Blocks that break before the invoke's name is whole. Upstream:
    /// `earlyBreaks` (tool_dsml_stream_test.zig:206).
    pub fn early_breaks(sp: &'static Spelling) -> Vec<String> {
        let q = "\" string=\"true\">";
        vec![
            format!(
                "{}launch\">{}q{}a{}{}{}",
                sp.open, sp.invoke_open, sp.param_open, q, sp.param_close, sp.invoke_close,
            ) + sp.close,
            format!("{}x{}lookup\">{}{}", sp.open, sp.invoke_open, sp.invoke_close, sp.close),
            format!("{}{}lookup\" >{}{}", sp.open, sp.invoke_open, sp.invoke_close, sp.close),
            format!("{}\n{}", sp.open, sp.close),
        ]
    }

    /// Blocks whose invoke is whole and offered, then break. Upstream:
    /// `lateBreaks` (tool_dsml_stream_test.zig:222).
    pub fn late_breaks(sp: &'static Spelling) -> Vec<String> {
        let q = "\" string=\"true\">";
        let other_invoke = &crate::tool_dsml::SPELLINGS_TABLE[if std::ptr::eq(
            sp,
            &crate::tool_dsml::SPELLINGS_TABLE[1],
        ) {
            0
        } else {
            1
        }];
        let other = &crate::tool_dsml::SPELLINGS_TABLE[if std::ptr::eq(
            sp,
            &crate::tool_dsml::SPELLINGS_TABLE[0],
        ) {
            1
        } else {
            0
        }];
        let first = format!(
            "{}{}lookup\">{}q{}a{}",
            sp.open, sp.invoke_open, sp.param_open, q, sp.param_close
        );
        let close = sp.close;
        vec![
            format!(
                "{}{}lookup\">{}q\" string=\"yes\">a{}{}{}",
                sp.open, sp.invoke_open, sp.param_open, sp.param_close, sp.invoke_close, close
            ),
            format!(
                "{}{}lookup\">{}q\">a{}{}{}",
                sp.open, sp.invoke_open, sp.param_open, sp.param_close, sp.invoke_close, close
            ),
            format!(
                "{}{}lookup\">{}n\" string=\"false\">{{oops{}{}q{}b{}{}{}",
                sp.open,
                sp.invoke_open,
                sp.param_open,
                sp.param_close,
                sp.param_open,
                q,
                sp.param_close,
                sp.invoke_close,
                close
            ),
            format!(
                "{}{}lookup\">{}q{}<tool_call><function=lookup></function></tool_call>",
                sp.open, sp.invoke_open, sp.param_open, q
            ),
            format!("{first}{close}"),
            format!("{first}{}{close}", other_invoke.invoke_close),
            format!(
                "{first}x{}n{}b{}{}{close}",
                sp.param_open, q, sp.param_close, sp.invoke_close
            ),
            format!(
                "{}{}lookup\">{}q{}a{}b{}{}{close}",
                sp.open,
                sp.invoke_open,
                sp.param_open,
                q,
                sp.invoke_close,
                sp.param_close,
                sp.invoke_close
            ),
            format!(
                "{}{}lookup\">{}q{}a{}{}{}",
                sp.open, sp.invoke_open, other.param_open, q, other.param_close, sp.invoke_close, close
            ),
            format!(
                "{}{}lookup\">{}q{}a{}{}{}",
                sp.open,
                sp.invoke_open,
                sp.param_open,
                q,
                other.param_close,
                other_invoke.invoke_close,
                other.close
            ),
        ]
    }

    /// Upstream: `tool_dsml_stream_test.zig:237  test "a DSML block that
    /// breaks before its invoke name sends nothing at any byte, as the whole
    /// reply makes no call"`.
    #[test]
    fn a_dsml_block_that_breaks_before_its_invoke_name_sends_nothing() {
        let tools = tools();
        for sp in &crate::tool_dsml::SPELLINGS_TABLE {
            for text in early_breaks(sp) {
                assert!(crate::tool_parse::parse(&text, &tools, None).calls.is_none(), "{text}");
                let mut s = Streamer::new(&tools);
                let mut out = Vec::new();
                for n in boundaries(&text).into_iter().skip(1) {
                    s.feed(&text[..n], &mut out);
                }
                assert_eq!(out.len(), 0, "{text}");
                assert!(!s.streamed() && !s.open());
                let xml = "<tool_call>\n<function=lookup>\n<parameter=q>\nb\n</parameter>\n</function>\n</tool_call>";
                let after = format!("{text}{xml}");
                assert_eq!(joined(&bytewise(&tools, &after)), whole(&tools, &after).0);
            }
        }
    }

    /// Upstream: `tool_dsml_stream_test.zig:256  test "a DSML block that
    /// breaks after its invoke name: the header stands while the whole reply
    /// keeps the text"`.
    #[test]
    fn a_dsml_block_that_breaks_after_its_invoke_name_keeps_the_header() {
        let tools = tools();
        for sp in &crate::tool_dsml::SPELLINGS_TABLE {
            for text in late_breaks(sp) {
                assert!(crate::tool_parse::parse(&text, &tools, None).calls.is_none(), "{text}");
                let deltas = bytewise(&tools, &text);
                assert_eq!(names(&deltas), "lookup ", "{text}");
                assert!(!deltas.is_empty());
            }
        }
    }

    /// Upstream: `tool_dsml_stream_test.zig:270  test "a DSML block that
    /// breaks after a header went out: the whole reply keeps it as text, the
    /// stream sent the call"`.
    #[test]
    fn a_dsml_block_that_breaks_after_a_header_went_out_keeps_the_stream_call() {
        let tools = tools();
        let sp = &crate::tool_dsml::SPELLINGS_TABLE[1];
        let head = format!(
            "{}{}lookup\">{}q\" string=\"true\">a{}{}",
            sp.open, sp.invoke_open, sp.param_open, sp.param_close, sp.param_open
        );
        let cases = [
            (
                format!(
                    "{head}n\" string=\"yes\">3{}{}{}",
                    sp.param_close, sp.invoke_close, sp.close
                ),
                "{\"q\":\"a\"",
            ),
            (
                format!(
                    "{head}n\" string=\"false\">{{oops{}{}{}",
                    sp.param_close, sp.invoke_close, sp.close
                ),
                "{\"q\":\"a\",\"n\":",
            ),
            (
                format!(
                    "{head}n\" string=\"true\">b{}{}{}launch\">{}{}",
                    sp.param_close, sp.invoke_close, sp.invoke_open, sp.invoke_close, sp.close
                ),
                "{\"q\":\"a\",\"n\":\"b\"}",
            ),
        ];
        for (text, want) in cases {
            assert!(
                crate::tool_parse::parse(&text, &tools, None).calls.is_none(),
                "{text}"
            );
            let deltas = bytewise(&tools, &text);
            assert_eq!(names(&deltas), "lookup ");
            assert_eq!(joined(&deltas), want);
        }
    }

    /// Upstream: `tool_dsml_stream_test.zig:290  test "a call whose first
    /// parameter is long streams while it is written, in every spelling"`.
    #[test]
    fn a_call_whose_first_parameter_is_long_streams_while_it_is_written() {
        let tools = tools();
        let value = "x".repeat(2000);
        for sp in &crate::tool_dsml::SPELLINGS_TABLE {
            let text = block(sp, &[invoke(sp, "write_file", &[("content", true, &value)])]);
            let closer = text.rfind(sp.param_close).unwrap();
            let mut s = Streamer::new(&tools);
            let mut out = Vec::new();
            let mut early = 0usize;
            let ends = boundaries(&text);
            let mut idx = 3usize;
            while idx < ends.len() {
                let end = ends[idx];
                s.feed(&text[..end], &mut out);
                if end < closer {
                    early = out.len();
                }
                idx += 3;
            }
            s.feed(&text, &mut out);
            assert_eq!(names(&out), "write_file ");
            assert!(early > 2);
            assert_eq!(joined(&out), whole(&tools, &text).0);
            assert!(!s.open());
        }
    }

    /// Upstream: `tool_dsml_stream_test.zig:317  test "a repeated DSML key
    /// streams both pairs, as XML and GLM do; the whole reply keeps the last"`.
    #[test]
    fn a_repeated_dsml_key_streams_both_pairs() {
        let tools = tools();
        let text = block(
            &crate::tool_dsml::SPELLINGS_TABLE[1],
            &[invoke(
                &crate::tool_dsml::SPELLINGS_TABLE[1],
                "lookup",
                &[("q", true, "a"), ("q", true, "b")],
            )],
        );
        assert_eq!(joined(&bytewise(&tools, &text)), "{\"q\":\"a\",\"q\":\"b\"}");
        assert_eq!(whole(&tools, &text).0, "{\"q\":\"b\"}");
    }

    /// Upstream: `tool_dsml_stream_test.zig:327  test "a cut DSML value
    /// replays from the stream; a cut before the invoke name makes no call"`.
    #[test]
    fn a_cut_dsml_value_replays_from_the_stream_and_before_the_name_makes_no_call() {
        let tools = tools();
        let sp = &crate::tool_dsml::SPELLINGS_TABLE[1];
        let head = format!(
            "{}\n{}write_file\">\n{}path\" string=\"true\">notes.txt{}\n{}",
            sp.open, sp.invoke_open, sp.param_open, sp.param_close, sp.param_open
        );
        let cases = [
            (
                format!("{head}content\" string=\"true\">The history of</\u{ff5c}DSML\u{ff5c} par"),
                "{\"path\":\"notes.txt\",\"content\":\"The history of",
                true,
            ),
            (
                format!("{head}limit\" string=\"false\">12"),
                "{\"path\":\"notes.txt\",\"limit\":12",
                true,
            ),
            (
                format!("{head}content\" str"),
                "{\"path\":\"notes.txt\"",
                true,
            ),
            (
                format!(
                    "{}{}write_file\">{}path\" string=\"true\">notes",
                    sp.open, sp.invoke_open, sp.param_open
                ),
                "{\"path\":\"notes",
                true,
            ),
            (
                format!("{}{}write_fi", sp.open, sp.invoke_open),
                "",
                false,
            ),
        ];
        for (text, want_args, want_open) in cases {
            let mut s = Streamer::new(&tools);
            let mut out = Vec::new();
            s.finish_cut(&text, &mut out);
            assert_eq!(s.open(), want_open, "{text}");
            assert_eq!(joined(&out), want_args, "{text}");
        }
    }
}
