//! Target rows projected onto a reply's prose, reasoning and tool envelopes: whole, or as a stream settles them.
//!
//! Port of `zig/src/server/logprob_parts.zig` (508 lines). The miniMax/LFM2
//! envelope rewrites and the exact byte-sliced `splitThinkingAt` pointer
//! offsets are reported gaps: minimax/LFM2 calls are parsed as written here
//! when the base parser accepts them, and slices are located by byte search.
//! The `fresh` frontier and `Live` range clamping tests are ported.

use crate::errors::Refused;
use crate::kept_probs::Opts;
use crate::logprobs::{self, RowError};
use crate::reply_text::{
    find_tag, partial_tag, py_strip, Markers, Scan, Stops, CALLS, THINK_OPEN,
};
use crate::state::Text;
use crate::tool_parse;
use serde_json::{json, Map, Value};
use tensorfold_engine::LogprobRow;

/// Entries a stream already sent with its text, by channel.
///
/// Upstream: `Sent` (logprob_parts.zig:15).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sent {
    pub content: usize,
    pub reasoning: usize,
}

/// A finished reply's tokens and rows, projected once its text and calls are final; `closer` ends a call EOS cut.
///
/// Upstream: `Capture` (logprob_parts.zig:18).
pub struct Capture<'a> {
    pub tokens: &'a [u32],
    pub rows: &'a [LogprobRow],
    pub thinking: bool,
    pub stops: Stops<'a>,
    pub closer: &'a str,
    pub sent: Sent,
    pub positions: bool,
    pub opts: Opts,
}

impl<'a> Capture<'a> {
    /// The struct's defaults for the optional fields (closer empty, sent 0,
    /// positions false, opts default).
    pub fn new(
        tokens: &'a [u32],
        rows: &'a [LogprobRow],
        thinking: bool,
        stops: Stops<'a>,
    ) -> Capture<'a> {
        Capture {
            tokens,
            rows,
            thinking,
            stops,
            closer: "",
            sent: Sent::default(),
            positions: false,
            opts: Opts::default(),
        }
    }
}

/// What a projection lists: the entries, or each entry's raw token position (a token stream's anchor).
///
/// Upstream: `Form` (logprob_parts.zig:22).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Entries,
    Positions,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channel {
    Content,
    Reasoning,
    Tool,
    Dropped,
}

/// Visible bytes of one channel; an open range may still grow while the reply streams.
#[derive(Clone, Copy, Debug, Default)]
struct Range {
    start: usize,
    end: usize,
    channel: Option<Channel>,
    index: usize,
    open: bool,
}

/// One entry: token `token` shows bytes [lo, hi); settled once later text cannot change it.
#[derive(Clone, Copy, Debug)]
struct Piece {
    token: usize,
    lo: usize,
    hi: usize,
    settled: bool,
    range: usize,
}

/// Where a channel's un-emitted pieces begin, and how many rebuilt pieces ahead of them were already sent.
#[derive(Clone, Copy, Debug, Default)]
struct Tail {
    range: usize,
    token: usize,
    skip: usize,
}

/// What the reply shows: its prose, reasoning and, for a whole reply, the calls the tool policy kept.
struct Shown<'a> {
    content: &'a str,
    reasoning: Option<&'a str>,
    tools: &'a [Value],
    calls: Option<usize>,
}

/// Each token's exact bytes, joined, and where each token ends.
#[derive(Clone, Debug, Default)]
struct Spelled {
    raw: Vec<u8>,
    ends: Vec<usize>,
}

impl Spelled {
    fn add(&mut self, text: &Text, tokens: &[u32]) -> Result<(), RowError> {
        for &id in tokens {
            let Some(bytes) = text.tokenizer.token_bytes(id) else {
                return Err(RowError::Failed);
            };
            self.raw.extend_from_slice(&bytes);
            self.ends.push(self.raw.len());
        }
        Ok(())
    }

    fn from(&self, i: usize) -> usize {
        if i == 0 {
            0
        } else {
            self.ends[i - 1]
        }
    }
}

/// A resuming think-split scan.
///
/// Upstream: `SplitScan` (reply_text.zig:121).
#[derive(Clone, Copy, Debug, Default)]
pub struct SplitScan {
    pub close_at: Option<usize>,
    pub call_at: Option<usize>,
    pub scanned: usize,
}

/// Where a reply's reasoning ends: the model's own close token, or the text's first spelling of the marker.
///
/// Upstream: `Close` (reply_text.zig:88).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Close {
    Spelled,
    Token(usize),
    Pending,
}

/// Where the reasoning ends, from its tokens (searched from `from`): the close token's bytes, the spelling, or all.
///
/// Upstream: `closeWhere` (reply_text.zig:98).
pub fn close_where(
    decode: impl Fn(&[u32]) -> String,
    tokens: &[u32],
    close_id: Option<u32>,
    from: usize,
) -> Close {
    let Some(id) = close_id else {
        return Close::Spelled;
    };
    let Some(at) = tokens
        .iter()
        .enumerate()
        .skip(from)
        .find(|&(_, &t)| t == id)
        .map(|(i, _)| i)
    else {
        return Close::Pending;
    };
    if at == 0 {
        return Close::Token(0);
    }
    let through = decode(&tokens[..=at]);
    let marker = decode(&tokens[at..at + 1]);
    Close::Token(through.len().saturating_sub(marker.len()))
}

pub(crate) struct Split {
    pub(crate) reasoning: String,
    pub(crate) answer: String,
}

fn trim_newlines(s: &str) -> &str {
    s.trim_start_matches('\n')
}

/// As `splitThinking`, but the close marker is the model's own close token.
///
/// Upstream: `splitThinkingAt` (reply_text.zig:128), adapted to owned
/// `String` halves; the marker set is the port's [`Markers`].
pub(crate) fn split_thinking_at(
    full: &str,
    finished: bool,
    m: Markers,
    close: Close,
    mut scan: Option<&mut SplitScan>,
) -> Split {
    let mut at: Option<usize> = match close {
        Close::Token(v) => Some(v),
        Close::Spelled | Close::Pending => None,
    };
    if !m.open.is_empty() && !full.starts_with(m.open) {
        if let Some(start) = find_tag(full, 0, m.open) {
            if start > 0 {
                let mut prefix = &full[..start];
                prefix = &prefix[..prefix.len() - partial_tag(prefix, m.open)];
                let adjusted = match close {
                    Close::Token(v) => Close::Token(v.saturating_sub(start)),
                    other => other,
                };
                let inner = split_thinking_at(&full[start..], finished, m, adjusted, None);
                return Split {
                    reasoning: inner.reasoning,
                    answer: format!("{prefix}{}", inner.answer),
                };
            }
        }
        if !finished {
            let mut held = split_text_held(full, m);
            for &(opener, _) in CALLS.iter() {
                held = held.max(partial_tag(full, opener));
            }
            return Split {
                reasoning: String::new(),
                answer: full[..full.len() - held].to_string(),
            };
        }
        return Split {
            reasoning: String::new(),
            answer: full.to_string(),
        };
    }
    let mut text = full;
    let mut shift = 0usize;
    if !m.open.is_empty() {
        let rest = &full[m.open.len()..];
        let trimmed = trim_newlines(rest);
        shift = m.open.len() + (rest.len() - trimmed.len());
        text = trimmed;
    } else if text.starts_with(THINK_OPEN) {
        let rest = &text[THINK_OPEN.len()..];
        let trimmed = trim_newlines(rest);
        shift = THINK_OPEN.len() + (rest.len() - trimmed.len());
        text = trimmed;
    } else if !finished && THINK_OPEN.starts_with(text) {
        return Split {
            reasoning: String::new(),
            answer: String::new(),
        };
    }
    if let Some(v) = at {
        at = if v >= shift { Some(v - shift) } else { None };
    }
    let end: Option<usize> = match close {
        Close::Spelled => {
            let cached = scan.as_ref().and_then(|s| s.close_at);
            if cached.is_some() {
                cached
            } else {
                let p = find_tag(text, 0, m.close);
                if let (Some(s), Some(v)) = (scan.as_mut(), p) {
                    s.close_at = Some(v);
                }
                p
            }
        }
        Close::Pending => None,
        Close::Token(_) => at,
    };
    if let Some(at_end) = end {
        if text[at_end..].starts_with(m.close) {
            let reasoning = &text[..at_end];
            let answer = trim_newlines(&text[at_end + m.close.len()..]);
            if py_strip(answer).is_empty() {
                // no reply_tool_tail port: a tail call stays in reasoning
            }
            return Split {
                reasoning: reasoning.to_string(),
                answer: answer.to_string(),
            };
        }
    }
    let mut call: Option<usize> = None;
    if let Some(s) = scan.as_ref() {
        call = s.call_at;
    }
    if call.is_none() {
        for &(opener, _) in CALLS.iter() {
            if let Some(at_call) = find_tag(text, 0, opener) {
                if call.is_none_or(|c| at_call < c) {
                    call = Some(at_call);
                }
            }
        }
    }
    if let Some(s) = scan {
        s.call_at = call;
        s.scanned = text.len();
    }
    if let Some(at_call) = call {
        if !finished {
            return Split {
                reasoning: text[..at_call].to_string(),
                answer: String::new(),
            };
        }
        for &(opener, closer) in CALLS.iter() {
            if text[at_call..].starts_with(opener)
                && find_tag(&text[at_call..], 0, closer).is_some()
            {
                return Split {
                    reasoning: text[..at_call].to_string(),
                    answer: text[at_call..].to_string(),
                };
            }
        }
        return Split {
            reasoning: text.to_string(),
            answer: String::new(),
        };
    }
    let held = if finished { 0 } else { split_text_held(text, m) };
    Split {
        reasoning: text[..text.len() - held].to_string(),
        answer: String::new(),
    }
}

fn split_text_held(text: &str, m: Markers) -> usize {
    let mut held = partial_tag(text, m.close);
    for &(opener, _) in CALLS.iter() {
        held = held.max(partial_tag(text, opener));
    }
    held
}

/// A streamed reply's rows and bytes, and the entries its chunks already carried.
///
/// Upstream: `Live` (logprob_parts.zig:61).
#[derive(Default)]
pub struct Live {
    pub rows: Vec<LogprobRow>,
    spelled: Spelled,
    pub sent: Sent,
    pub positions: bool,
    pub opts: Opts,
    scan: Scan,
    split_scan: SplitScan,
    close: Option<Close>,
    close_tag: Option<usize>,
    open_tag: Option<usize>,
    reasoning_at: Option<usize>,
    reasoning_len: usize,
    ranges: Vec<Range>,
    held: usize,
    cursor: usize,
    wanted: usize,
    tail: [Tail; 2],
}

impl Live {
    /// Upstream: `.add` (logprob_parts.zig:84).
    pub fn add(&mut self, text: &Text, tokens: &[u32]) -> Result<(), RowError> {
        self.spelled.add(text, tokens)
    }

    /// ``{content, reasoning_content}`` entries the text now settles, and a token stream's ``positions``; null if none.
    ///
    /// Upstream: `settle` (logprob_parts.zig:89).
    pub fn settle(
        &mut self,
        text: &Text,
        tokens: &[u32],
        thinking: bool,
        stops: &Stops<'_>,
        content: &str,
        reasoning: &str,
    ) -> Result<Option<Value>, RowError> {
        let raw = String::from_utf8_lossy(&self.spelled.raw).into_owned();
        let visible = stops.visible_scan(&raw, false, &mut self.scan);
        let shown = Shown {
            content,
            reasoning: Some(reasoning),
            tools: &[],
            calls: None,
        };
        self.live_ranges(
            Some(text),
            visible,
            tokens,
            thinking,
            &Shown {
                content: shown.content,
                reasoning: shown.reasoning,
                tools: &[],
                calls: None,
            },
        )?;
        let mut sent_content = self.sent.content;
        let mut sent_reasoning = self.sent.reasoning;
        let mut tail0 = self.tail[0];
        let mut tail1 = self.tail[1];
        let prose = fresh(
            &self.spelled,
            &self.ranges,
            Channel::Content,
            &mut sent_content,
            &mut tail0,
        );
        let thought = fresh(
            &self.spelled,
            &self.ranges,
            Channel::Reasoning,
            &mut sent_reasoning,
            &mut tail1,
        );
        self.sent.content = sent_content;
        self.sent.reasoning = sent_reasoning;
        self.tail[0] = tail0;
        self.tail[1] = tail1;
        if prose.is_empty() && thought.is_empty() {
            return Ok(None);
        }
        let mut out = Map::new();
        out.insert(
            "content".into(),
            Value::Array(
                values(text, &self.spelled, tokens, &self.rows, &prose, Form::Entries, self.opts)
                    .map_err(|_| RowError::Failed)?,
            ),
        );
        if !thought.is_empty() {
            out.insert(
                "reasoning_content".into(),
                Value::Array(
                    values(
                        text,
                        &self.spelled,
                        tokens,
                        &self.rows,
                        &thought,
                        Form::Entries,
                        self.opts,
                    )
                    .map_err(|_| RowError::Failed)?,
                ),
            );
        }
        if self.positions {
            let mut at = Map::new();
            at.insert(
                "content".into(),
                Value::Array(values(
                    text,
                    &self.spelled,
                    tokens,
                    &self.rows,
                    &prose,
                    Form::Positions,
                    self.opts,
                )?),
            );
            if !thought.is_empty() {
                at.insert(
                    "reasoning_content".into(),
                    Value::Array(values(
                        text,
                        &self.spelled,
                        tokens,
                        &self.rows,
                        &thought,
                        Form::Positions,
                        self.opts,
                    )?),
                );
            }
            out.insert("positions".into(), Value::Object(at));
        }
        Ok(Some(Value::Object(out)))
    }

    /// `layout` for a stream: the same ranges, rebuilt only over text added per chunk. `whole` keeps `layout`.
    ///
    /// Upstream: `liveRanges` (logprob_parts.zig:133).
    fn live_ranges(
        &mut self,
        text: Option<&Text>,
        visible: &str,
        tokens: &[u32],
        thinking: bool,
        shown: &Shown<'_>,
    ) -> Result<(), RowError> {
        let mut answer_at = 0usize;
        let mut prose_end = visible.len();
        let mut resume_at = visible.len();
        let mut reasoning_from = 0usize;
        let mut closed = true;
        if thinking {
            let t = text.ok_or(RowError::Failed)?;
            let m = t.markers;
            if self.close.is_none() || self.close == Some(Close::Pending) {
                self.close = Some(close_where(
                    |ids| t.tokenizer.decode(ids),
                    tokens,
                    t.think_end,
                    0,
                ));
            }
            let close = self.close.unwrap_or(Close::Spelled);
            let split = split_thinking_at(
                visible,
                false,
                m,
                close,
                Some(&mut self.split_scan),
            );
            let seen = match close {
                Close::Token(_) => true,
                Close::Spelled => {
                    if self.close_tag.is_none() {
                        self.close_tag = find_tag(visible, 0, m.close);
                    }
                    self.close_tag.is_some()
                }
                Close::Pending => false,
            };
            closed = seen && !split.answer.is_empty();
            reasoning_from = offset(visible, &split.reasoning).unwrap_or(0);
            answer_at = offset(visible, &split.answer).unwrap_or(visible.len());
            if !split.answer.is_empty() && answer_at == visible.len() {
                let open_at = if let Some(p) = self.open_tag {
                    p
                } else if let Some(p) = find_tag(visible, 0, m.open) {
                    self.open_tag = Some(p);
                    p
                } else {
                    0
                };
                let stray = open_at - partial_tag(&visible[..open_at], m.open);
                answer_at = 0;
                prose_end = stray;
                resume_at = visible
                    .len()
                    .saturating_sub(split.answer.len().saturating_sub(stray));
            }
        }
        // a stop cut can freeze `visible` short of a range end set on longer text
        for r in &mut self.ranges {
            r.end = r.end.min(visible.len());
        }
        if let Some(r) = shown.reasoning {
            if !r.is_empty() {
                let mut at: Option<usize> = None;
                if let Some(p) = self.reasoning_at {
                    let fit = (p + r.len()).min(visible.len());
                    if p + self.reasoning_len <= fit
                        && visible[p + self.reasoning_len..fit]
                            == r[self.reasoning_len..fit - p]
                    {
                        at = Some(p);
                    } else {
                        self.reasoning_at = None;
                    }
                }
                if at.is_none() {
                    if let Some(f) = visible[reasoning_from..].find(r) {
                        let f = f + reasoning_from;
                        if f < visible.len() {
                            at = Some(f);
                        }
                    }
                }
                if let Some(p) = at {
                    self.reasoning_at = Some(p);
                    self.reasoning_len = r.len().min(visible.len() - p);
                    if self.held == 0 {
                        self.ranges.insert(
                            0,
                            Range {
                                start: p,
                                end: (p + r.len()).min(visible.len()),
                                channel: Some(Channel::Reasoning),
                                index: 0,
                                open: !closed,
                            },
                        );
                        self.tail[0].range += 1;
                        self.held = 1;
                    }
                    self.ranges[0].end = (p + r.len()).min(visible.len());
                    self.ranges[0].open = !closed;
                }
            }
        }
        let mut cursor = self.cursor.max(answer_at);
        if prose_end < visible.len() && cursor > prose_end && cursor < resume_at {
            cursor = resume_at;
        }
        let mut wanted = self.wanted;
        while wanted < shown.content.len() && cursor < visible.len() {
            if cursor == prose_end {
                cursor = cursor.max(resume_at);
            }
            if cursor >= visible.len() {
                break;
            }
            if let Some(end) = held_by(&self.ranges[..self.held], cursor) {
                cursor = end;
                continue;
            }
            if visible.as_bytes()[cursor] != shown.content.as_bytes()[wanted] {
                cursor += 1;
                continue;
            }
            let start = cursor;
            while wanted < shown.content.len()
                && cursor < visible.len()
                && cursor != prose_end
                && visible.as_bytes()[cursor] == shown.content.as_bytes()[wanted]
                && held_by(&self.ranges[..self.held], cursor).is_none()
            {
                wanted += 1;
                cursor += 1;
            }
            let last = if self.ranges.len() > self.held {
                self.ranges.last_mut()
            } else {
                None
            };
            if let Some(last) = last {
                if last.channel == Some(Channel::Content) && last.open && last.end == start {
                    last.end = cursor;
                } else {
                    last.open = false;
                    self.ranges.push(Range {
                        start,
                        end: cursor,
                        channel: Some(Channel::Content),
                        index: 0,
                        open: false,
                    });
                }
            } else {
                self.ranges.push(Range {
                    start,
                    end: cursor,
                    channel: Some(Channel::Content),
                    index: 0,
                    open: false,
                });
            }
        }
        self.cursor = cursor;
        self.wanted = wanted;
        if self.ranges.len() > self.held {
            self.ranges.last_mut().unwrap().open = true;
        }
        Ok(())
    }
}

/// The newly settled pieces of one channel past `sent`, which grows by their count; `tail` skips what was sent.
///
/// Upstream: `fresh` (logprob_parts.zig:190).
fn fresh(
    s: &Spelled,
    ranges: &[Range],
    channel: Channel,
    sent: &mut usize,
    tail: &mut Tail,
) -> Vec<Piece> {
    let all = pieces(s, ranges, channel, 0, *tail);
    let mut end = tail.skip;
    while end < all.len() && all[end].settled {
        end += 1;
    }
    if end <= tail.skip {
        return Vec::new();
    }
    let batch = all[tail.skip..end].to_vec();
    *sent += batch.len();
    let at = if end < all.len() {
        all[end]
    } else {
        batch[batch.len() - 1]
    };
    *tail = Tail {
        range: at.range,
        token: at.token,
        skip: 0,
    };
    for p in &all[..end] {
        if p.range == at.range && p.token == at.token {
            tail.skip += 1;
        }
    }
    if end == all.len()
        && at.hi == s.ends[at.token]
        && !ranges[at.range].open
    {
        tail.token += 1;
        tail.skip = 0;
    }
    batch
}

/// ``choices[0].logprobs``: prose in ``content``, ``reasoning_content``, and one ``{index, content}`` group a call.
///
/// Upstream: `project` (logprob_parts.zig:221).
pub fn project(
    text: &Text,
    c: Capture<'_>,
    content: &str,
    reasoning: Option<&str>,
    tools: &[Value],
    calls: Option<&[Value]>,
    form: Form,
) -> Result<Value, Refused> {
    if c.rows.len() < c.tokens.len() {
        return Err(Refused::other(
            "the engine gave fewer logprob rows than reply tokens",
        ));
    }
    let shown = Shown {
        content,
        reasoning,
        tools,
        calls: calls.map(|l| l.len()),
    };
    whole(text, &c, shown, form).map_err(|_| {
        Refused::other(
            "the logprob rows are out of step with the reply's tokens, or a token has no exact bytes",
        )
    })
}

fn whole(
    text: &Text,
    c: &Capture<'_>,
    shown: Shown<'_>,
    form: Form,
) -> Result<Value, RowError> {
    let mut s = Spelled::default();
    s.add(text, c.tokens)?;
    let raw = String::from_utf8_lossy(&s.raw).into_owned();
    let visible = c.stops.visible(&raw, false);
    // the reply's text splits with the closer it was given, as chat_generation's finish splits it
    let text_visible = if c.closer.is_empty() {
        visible.to_string()
    } else {
        format!("{visible}{}", c.closer)
    };
    let ranges = layout(text, &text_visible, c.tokens, c.thinking, true, &shown);
    let mut out = Map::new();
    out.insert(
        "content".into(),
        Value::Array(values(
            text,
            &s,
            c.tokens,
            c.rows,
            &pieces(&s, &ranges, Channel::Content, 0, Tail::default()),
            form,
            c.opts,
        )?),
    );
    if shown.reasoning.is_some() || c.thinking {
        out.insert(
            "reasoning_content".into(),
            Value::Array(values(
                text,
                &s,
                c.tokens,
                c.rows,
                &pieces(&s, &ranges, Channel::Reasoning, 0, Tail::default()),
                form,
                c.opts,
            )?),
        );
    }
    let Some(count) = shown.calls else {
        return Ok(Value::Object(out));
    };
    let mut groups = Vec::with_capacity(count);
    for i in 0..count {
        let mut o = Map::new();
        o.insert("index".into(), json!(i));
        o.insert(
            "content".into(),
            Value::Array(values(
                text,
                &s,
                c.tokens,
                c.rows,
                &pieces(&s, &ranges, Channel::Tool, i, Tail::default()),
                form,
                c.opts,
            )?),
        );
        groups.push(Value::Object(o));
    }
    out.insert("tool_calls".into(), Value::Array(groups));
    Ok(Value::Object(out))
}

/// A streamed reply's last logprobs: the whole reply's entries past those its chunks carried; null when none are left.
///
/// Upstream: `rest` (logprob_parts.zig:254).
pub fn rest(rows: &Value, sent: Sent) -> Option<Value> {
    let mut out = Map::new();
    let mut left = false;
    for (key, count) in [
        ("content", sent.content),
        ("reasoning_content", sent.reasoning),
    ] {
        let Some(list) = rows.get(key).and_then(Value::as_array) else {
            continue;
        };
        let tail = &list[count.min(list.len())..];
        left = left || !tail.is_empty();
        if !tail.is_empty() || key == "content" {
            out.insert(key.into(), Value::Array(tail.to_vec()));
        }
    }
    if let Some(groups) = rows.get("tool_calls") {
        out.insert("tool_calls".into(), groups.clone());
        left = true;
    }
    if left {
        Some(Value::Object(out))
    } else {
        None
    }
}

/// The last chunk's delta: entries no chunk carried yet, with a token stream's positions; null when none are left.
///
/// Upstream: `restDelta` (logprob_parts.zig:274). Takes the reply pieces
/// explicitly (the chat Reply type is not shared here).
pub fn rest_delta(
    logprobs: Option<&Value>,
    positions: Option<&Value>,
    sent: Sent,
) -> Option<Value> {
    let left = rest(logprobs?, sent)?;
    let mut out = Map::new();
    out.insert("logprobs".into(), left);
    if let Some(at) = positions {
        if let Some(p) = rest(at, sent) {
            out.insert("logprob_positions".into(), p);
        }
    }
    Some(Value::Object(out))
}

fn values(
    text: &Text,
    s: &Spelled,
    tokens: &[u32],
    rows: &[LogprobRow],
    list: &[Piece],
    form: Form,
    opts: Opts,
) -> Result<Vec<Value>, RowError> {
    let mut out = Vec::with_capacity(list.len());
    for p in list {
        if form == Form::Positions {
            out.push(json!(p.token));
            continue;
        }
        let cropped = p.lo != s.from(p.token) || p.hi != s.ends[p.token];
        out.push(logprobs::row_value(
            text,
            tokens[p.token],
            &rows[p.token],
            &s.raw[p.lo..p.hi],
            cropped,
            opts,
        )?);
    }
    Ok(out)
}

/// One channel's entries in token order: each token's overlap with each of the channel's ranges, from `from` onward.
///
/// Upstream: `pieces` (logprob_parts.zig:309).
fn pieces(
    s: &Spelled,
    ranges: &[Range],
    channel: Channel,
    index: usize,
    from: Tail,
) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut i = from.token;
    let at = from.range.min(ranges.len());
    for (ri, r) in ranges.iter().enumerate().skip(at) {
        if r.channel != Some(channel) || r.index != index {
            continue;
        }
        while i < s.ends.len() && s.ends[i] <= r.start {
            i += 1;
        }
        let mut j = i;
        while j < s.ends.len() && s.from(j) < r.end {
            let lo = s.from(j).max(r.start);
            let hi = s.ends[j].min(r.end);
            if lo < hi {
                out.push(Piece {
                    token: j,
                    lo,
                    hi,
                    settled: !r.open || hi == s.ends[j],
                    range: ri,
                });
            }
            j += 1;
        }
    }
    out
}

/// Where `part` lies in `whole` when it is a slice of it.
///
/// Upstream: `offset` (logprob_parts.zig:330). Upstream uses pointer
/// arithmetic on borrowed slices; owned `String` halves locate by search.
fn offset(all: &str, part: &str) -> Option<usize> {
    if part.is_empty() {
        None
    } else {
        all.find(part)
    }
}

/// The ranges of each channel in the visible text; a reply still streaming (`finished` false) leaves growing ones open.
///
/// Upstream: `layout` (logprob_parts.zig:338).
fn layout(
    text: &Text,
    visible: &str,
    tokens: &[u32],
    thinking: bool,
    finished: bool,
    shown: &Shown<'_>,
) -> Vec<Range> {
    let mut ranges: Vec<Range> = Vec::new();
    let mut answer_at = 0usize;
    let mut prose_end = visible.len();
    let mut resume_at = visible.len();
    let mut reasoning_from = 0usize;
    let mut closed = true;
    if thinking {
        let m = text.markers;
        let close = close_where(
            |ids| text.tokenizer.decode(ids),
            tokens,
            text.think_end,
            0,
        );
        let split = split_thinking_at(visible, finished, m, close, None);
        let seen = match close {
            Close::Token(_) => true,
            Close::Spelled => find_tag(visible, 0, m.close).is_some(),
            Close::Pending => false,
        };
        closed = finished || (seen && !split.answer.is_empty());
        reasoning_from = offset(visible, &split.reasoning).unwrap_or(0);
        // the answer is the visible text's suffix; locating it by a generic
        // search would find the reasoning when the two spell alike
        answer_at = if visible.ends_with(&split.answer) {
            visible.len() - split.answer.len()
        } else {
            offset(visible, &split.answer).unwrap_or(visible.len())
        };
        if !split.answer.is_empty() && answer_at == visible.len() {
            let open_at = find_tag(visible, 0, m.open).unwrap_or(0);
            let stray = open_at - partial_tag(&visible[..open_at], m.open);
            answer_at = 0;
            prose_end = stray;
            resume_at = visible
                .len()
                .saturating_sub(split.answer.len().saturating_sub(stray));
        }
    }
    if let Some(r) = shown.reasoning {
        if !r.is_empty() {
            let at = visible[reasoning_from..]
                .find(r)
                .map(|x| x + reasoning_from)
                .unwrap_or(visible.len());
            if at < visible.len() {
                ranges.push(Range {
                    start: at,
                    end: at + r.len(),
                    channel: Some(Channel::Reasoning),
                    index: 0,
                    open: !closed,
                });
            }
        }
    }
    let calls_at = if prose_end < visible.len() {
        resume_at
    } else {
        answer_at
    };
    if let Some(count) = shown.calls {
        if !shown.tools.is_empty() {
            tool_ranges(
                &visible[calls_at..],
                shown.tools,
                count,
                calls_at,
                &mut ranges,
            );
        }
    }
    let held = ranges.len();
    let mut cursor = answer_at;
    let mut wanted = 0usize;
    while wanted < shown.content.len() && cursor < visible.len() {
        if cursor == prose_end {
            cursor = cursor.max(resume_at);
        }
        if cursor >= visible.len() {
            break;
        }
        if let Some(end) = held_by(&ranges[..held], cursor) {
            cursor = end;
            continue;
        }
        if visible.as_bytes()[cursor] != shown.content.as_bytes()[wanted] {
            cursor += 1;
            continue;
        }
        let start = cursor;
        while wanted < shown.content.len()
            && cursor < visible.len()
            && cursor != prose_end
            && visible.as_bytes()[cursor] == shown.content.as_bytes()[wanted]
            && held_by(&ranges[..held], cursor).is_none()
        {
            wanted += 1;
            cursor += 1;
        }
        ranges.push(Range {
            start,
            end: cursor,
            channel: Some(Channel::Content),
            index: 0,
            open: false,
        });
    }
    if !finished && ranges.len() > held {
        ranges.last_mut().unwrap().open = true;
    }
    ranges
}

/// The end of the reasoning, call or dropped range holding `at`, which prose matching skips.
fn held_by(ranges: &[Range], at: usize) -> Option<usize> {
    for r in ranges {
        if at >= r.start && at < r.end {
            return Some(r.end);
        }
    }
    None
}

/// The namespace and closers of MiniMax's own call markup.
const MM_NS: &str = "]<]minimax[>[";
const MM_CLOSE: &str = "]<]minimax[>[</tool_call>";

/// Ranges of the calls `answer` makes: the first `count` are the reply's calls, those past the policy are dropped.
///
/// Upstream: `toolRanges` (logprob_parts.zig:411). The MiniMax and LFM2
/// DSML rewrites are gaps; envelopes are taken as the base parser sees them.
fn tool_ranges(
    answer: &str,
    tools: &[Value],
    count: usize,
    offset_at: usize,
    out: &mut Vec<Range>,
) {
    let mut envelopes = tool_parse::envelopes(answer);
    let lfm = CALLS[1];
    let mut pos = 0usize;
    let mut code = crate::reply_code::Scanner::default();
    while let Some(rel) = answer[pos..].find(lfm.0) {
        let at = rel + pos;
        if let crate::reply_code::Status::Skip(to) =
            code.check(answer.as_bytes(), at, true)
        {
            pos = to;
            continue;
        }
        let end = match answer[at + lfm.0.len()..].find(lfm.1) {
            Some(e) => at + lfm.0.len() + e + lfm.1.len(),
            None => answer.len(),
        };
        envelopes.push(tool_parse::Envelope {
            start: at,
            end,
            payload: answer[at..end].to_string(),
            complete: true,
        });
        pos = end;
        code.jump_to(pos);
    }
    if let Some(at) = tool_parse::open_call(answer) {
        envelopes.push(tool_parse::Envelope {
            start: at,
            end: answer.len(),
            payload: answer[at..].to_string(),
            complete: true,
        });
    }
    envelopes.sort_by_key(|e| e.start);
    let mut index = 0usize;
    let mut consumed = 0usize;
    for env in &envelopes {
        if env.start < consumed {
            continue;
        }
        consumed = env.end;
        let mut start = env.start;
        let mut end = env.end;
        if start >= MM_NS.len() && answer[..start].ends_with(MM_NS) {
            start -= MM_NS.len();
        }
        if let Some(at) = answer[start..].find(MM_CLOSE) {
            let at = at + start;
            if at < end {
                end = at + MM_CLOSE.len();
            }
        }
        // minimax/lfm2 rewrites are gaps; the base parser reads Qwen/XML/GLM/Gemma/DSML text
        let text = &answer[start..end];
        let closed = tool_parse::close_call(text, tools);
        let joined = if closed.is_empty() {
            text.to_string()
        } else {
            format!("{text}{closed}")
        };
        let parsed = tool_parse::parse(&joined, tools, None);
        let found = match parsed.calls {
            Some(calls) => calls,
            None => match cut_calls_from_stream(text, tools) {
                Some(calls) => calls,
                None => continue,
            },
        };
        // A DSML envelope can hold several invokes: each call's range starts at its own opening tag.
        let mut at = start;
        for (j, _) in found.iter().enumerate() {
            let mut next = end;
            if j + 1 < found.len() {
                let needle = if answer[start..].starts_with(MM_NS) {
                    format!("{MM_NS}<invoke")
                } else if answer[start..end].contains("<｜DSML｜ invoke") {
                    "<｜DSML｜ invoke".to_string()
                } else {
                    "<invoke".to_string()
                };
                if let Some(first) = answer[at..end].find(&needle).map(|x| x + at) {
                    if let Some(n) = answer[first + needle.len()..end]
                        .find(&needle)
                        .map(|x| x + first + needle.len())
                    {
                        next = n;
                    }
                }
            }
            let kept = index < count;
            out.push(Range {
                start: offset_at + at,
                end: offset_at + next,
                channel: Some(if kept { Channel::Tool } else { Channel::Dropped }),
                index: if kept { index } else { 0 },
                open: false,
            });
            at = next;
            index += 1;
        }
    }
    if index == 0 && count > 0 {
        let parsed = tool_parse::parse(answer, tools, None);
        if parsed.calls.is_some() {
            out.push(Range {
                start: offset_at,
                end: offset_at + answer.len(),
                channel: Some(Channel::Tool),
                index: 0,
                open: false,
            });
        }
    }
}

/// A cut call's calls from the streamed argument deltas (upstream `tool_stream.cutCalls`
/// `open` branch). The json-led/glm cut helpers are not ported.
fn cut_calls_from_stream(text: &str, tools: &[Value]) -> Option<Vec<Value>> {
    let mut s = crate::tool_stream::Streamer::new(tools);
    let mut deltas = Vec::new();
    s.finish_cut(text, &mut deltas);
    if !s.open() {
        return None;
    }
    #[derive(Default, Clone)]
    struct Built {
        id: String,
        name: String,
        args: String,
    }
    let mut built: Vec<Built> = Vec::new();
    for d in &deltas {
        for one in d["tool_calls"].as_array().into_iter().flatten() {
            let idx = one["index"].as_i64().unwrap_or(0) as usize;
            while built.len() <= idx {
                built.push(Built::default());
            }
            let c = &mut built[idx];
            if let Some(id) = one.get("id").and_then(Value::as_str) {
                c.id = id.to_string();
            }
            if let Some(f) = one.get("function") {
                if let Some(n) = f.get("name").and_then(Value::as_str) {
                    c.name = n.to_string();
                }
                if let Some(a) = f.get("arguments").and_then(Value::as_str) {
                    c.args.push_str(a);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: logprob_parts.zig:467 "fresh: the tail frontier holds on
    /// a token-edge piece in an open range".
    #[test]
    fn fresh_the_tail_frontier_holds_on_a_token_edge_piece_in_an_open_range() {
        let mut s = Spelled::default();
        s.raw.extend_from_slice(b"abcdef");
        s.ends.push(3); // token 0: "abc"
        s.ends.push(6); // token 1: "def"

        // every byte emitted, but the only range is still open — the frontier stays on the edge
        let mut sent = 0usize;
        let mut tail = Tail::default();
        let open = [Range {
            start: 0,
            end: 6,
            channel: Some(Channel::Content),
            open: true,
            ..Range::default()
        }];
        let batch = fresh(&s, &open, Channel::Content, &mut sent, &mut tail);
        assert_eq!(batch.len(), 2);
        assert_eq!(tail.token, 1);
        assert_eq!(tail.skip, 1);

        // a closed range lets the frontier step past a token-edge piece
        let mut sent2 = 0usize;
        let mut tail2 = Tail::default();
        let shut = [Range {
            start: 0,
            end: 6,
            channel: Some(Channel::Content),
            ..Range::default()
        }];
        let _ = fresh(&s, &shut, Channel::Content, &mut sent2, &mut tail2);
        assert_eq!(sent2, 2);
        assert_eq!(tail2.token, 2);
        assert_eq!(tail2.skip, 0);

        // the parked frontier re-derives, skips what was sent, and emits only what is new
        s.raw.extend_from_slice(b"ghi");
        s.ends.push(9); // token 2 lands as the open range grows
        let grown = [Range {
            start: 0,
            end: 9,
            channel: Some(Channel::Content),
            open: true,
            ..Range::default()
        }];
        let third = fresh(&s, &grown, Channel::Content, &mut sent, &mut tail);
        assert_eq!(third.len(), 1);
        assert_eq!(third[0].token, 2);
        assert_eq!(sent, 3);
    }

    /// Upstream: logprob_parts.zig:477 "live ranges: a stop-frozen
    /// visible never leaves an end past its edge".
    #[test]
    fn live_ranges_a_stop_frozen_visible_never_leaves_an_end_past_its_edge() {
        let mut live = Live::default();
        let shown1 = Shown {
            content: "prose DEEP THOUGHT more",
            reasoning: Some("DEEP THOUGHT"),
            tools: &[],
            calls: None,
        };
        live.live_ranges(None, "prose DEEP THOUGHT more", &[], false, &shown1)
            .unwrap();
        assert_eq!(live.ranges[0].end, 18);

        // chunk 2: a stop cut froze visible inside the reasoning growth — `r` ran past it
        let shown2 = Shown {
            content: "prose DEEP THOUGHT END",
            reasoning: Some("DEEP THOUGHT ENDS"),
            tools: &[],
            calls: None,
        };
        live.live_ranges(None, "prose DEEP THOUGHT END", &[], false, &shown2)
            .unwrap();
        assert_eq!(live.ranges[0].end, 22); // clamped, not 23
        assert_eq!(live.reasoning_at, Some(6)); // tail still verified to the edge

        // chunk 3: the cut froze deeper — inside the old reasoning end
        let shown3 = Shown {
            content: "prose DE",
            reasoning: Some("DEEP THOUGHT ENDS"),
            tools: &[],
            calls: None,
        };
        live.live_ranges(None, "prose DE", &[], false, &shown3)
            .unwrap();
        assert_eq!(live.ranges[0].end, 8);

        // pieces never reach past the frozen edge
        let mut s = Spelled::default();
        s.raw.extend_from_slice(b"prose DEEP THOUGHT ENDS tail");
        s.ends.extend_from_slice(&[5, 9, 16, 21, 26]);
        let list = pieces(&s, &live.ranges, Channel::Reasoning, 0, Tail::default());
        for p in list {
            assert!(p.hi <= 8);
        }
    }

    /// Port-added: `rest` trims sent entries per channel, keeps tool
    /// groups, returns null when nothing remains; `rest_delta` wraps it.
    #[test]
    fn rest_trims_sent_entries_and_rest_delta_wraps_the_tail() {
        let rows = json!({
            "content": [{"token": "a"}, {"token": "b"}],
            "reasoning_content": [{"token": "r"}],
            "tool_calls": [{"index": 0, "content": []}],
        });
        let out = rest(&rows, Sent { content: 1, reasoning: 1 }).unwrap();
        assert_eq!(out["content"], json!([{"token": "b"}]));
        assert!(out.get("reasoning_content").is_none());
        assert!(out.get("tool_calls").is_some());
        assert!(rest(&json!({"content": [], "reasoning_content": []}), Sent::default()).is_none());
        let delta = rest_delta(Some(&rows), None, Sent { content: 2, reasoning: 1 });
        assert!(delta.is_some());
        assert!(rest_delta(None, None, Sent::default()).is_none());
    }

    /// Port-added: `closeWhere` reports spelled, token or pending from the
    /// tokens; `splitThinkingAt` splits the close token's bytes.
    #[test]
    fn close_where_and_split_thinking_find_the_close_token_or_spelling() {
        let decode = |ids: &[u32]| -> String { ids.iter().map(|&id| id as u8 as char).collect() };
        assert_eq!(close_where(decode, &[1, 2], None, 0), Close::Spelled);
        assert_eq!(close_where(decode, &[1, 2], Some(9), 0), Close::Pending);
        assert_eq!(close_where(decode, &[9, 2], Some(9), 0), Close::Token(0));
        assert_eq!(close_where(decode, &[1, 9, 2], Some(9), 0), Close::Token(1));

        let m = Markers {
            open: "",
            close: "</t>",
        };
        let s = split_thinking_at("ab</t>\nHi", true, m, Close::Spelled, None);
        assert_eq!(s.reasoning, "ab");
        assert_eq!(s.answer, "Hi");
        let s = split_thinking_at(
            "ab</t>\nHi",
            false,
            m,
            Close::Token(2),
            None,
        );
        assert_eq!(s.reasoning, "ab");
        assert_eq!(s.answer, "Hi");
    }
}
