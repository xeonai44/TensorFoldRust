//! Reply text as it streams: think blocks, tool markup held back, stop strings.
//!
//! Port of `zig/src/server/reply_text.zig`. The think markers here are upstream's
//! own bytes (reply_text.zig:7): Qwen's prompt opens the think block, so the
//! marker's `open` is empty and `close` is ``; the opener a reply writes
//! itself (Kolibri's template leaves the block to it) is `<think>`.

/// Upstream: reply_text.zig:5  pub const Markers = struct { open, close }.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Markers {
    pub open: &'static str,
    pub close: &'static str,
}

/// Qwen's think block. Upstream: `think_markers` (reply_text.zig:7).
pub const THINK_MARKERS: Markers = Markers {
    open: "",
    close: "</think>",
};

/// The opener a reply writes itself when its template leaves the think block to
/// it. Upstream: `think_open` (reply_text.zig:9).
pub const THINK_OPEN: &str = "<think>";

/// Gemma 4's thought channel. Upstream: `channel_markers` (reply_text.zig:10).
pub const CHANNEL_MARKERS: Markers = Markers {
    open: "<|channel>thought",
    close: "<channel|>",
};

/// (opener, closer) of a tool call's markup: Qwen's, Gemma 4's, DeepSeek-V4's
/// DSML block. Upstream: `calls` (reply_text.zig:12).
pub const CALLS: [(&str, &str); 6] = [
    ("<tool_call>", "</tool_call>"),
    ("<|tool_call>", "<tool_call|>"),
    (
        "<\u{ff5c}DSML\u{ff5c}tool_calls>",
        "</\u{ff5c}DSML\u{ff5c}tool_calls>",
    ),
    ("<|tool_call_start|>", "<|tool_call_end|>"),
    (
        "<\u{ff5c}DSML\u{ff5c} calls>",
        "</\u{ff5c}DSML\u{ff5c} calls>",
    ),
    (
        "<\u{ff5c}DSML\u{ff5c}function_calls>",
        "</\u{ff5c}DSML\u{ff5c}function_calls>",
    ),
];

/// `text.find(tag, from)` led by a scan for the tag's first byte.
/// Upstream: `findTag` (reply_text.zig:19).
/// One delta object: `key` set to `text` (reply_text.zig:584 deltaOf).
pub fn delta_of(key: &str, text: &str) -> serde_json::Value {
    let mut o = serde_json::Map::new();
    o.insert(key.to_owned(), serde_json::Value::String(text.to_owned()));
    serde_json::Value::Object(o)
}

pub fn find_tag(text: &str, from: usize, tag: &str) -> Option<usize> {
    let (text, tag) = (text.as_bytes(), tag.as_bytes());
    if tag.is_empty() {
        return if from <= text.len() { Some(from) } else { None };
    }
    let mut at = from;
    while at < text.len() {
        let i = text[at..].iter().position(|&b| b == tag[0])? + at;
        if text[i..].starts_with(tag) {
            return Some(i);
        }
        at = i + 1;
    }
    None
}

fn find(text: &str, tag: &str) -> Option<usize> {
    find_tag(text, 0, tag)
}

/// Upstream: `isChannel` (reply_text.zig:34).
pub fn is_channel(m: Markers) -> bool {
    m.close == CHANNEL_MARKERS.close
}

/// How many bytes at the end of `text` could begin `tag`.
/// Upstream: `partialTag` (reply_text.zig:39).
pub fn partial_tag(text: &str, tag: &str) -> usize {
    let (text, tag) = (text.as_bytes(), tag.as_bytes());
    if tag.is_empty() {
        return 0;
    }
    let mut k = (tag.len() - 1).min(text.len());
    while k > 0 {
        if text.ends_with(&tag[..k]) {
            return k;
        }
        k -= 1;
    }
    0
}

fn trim_newlines(s: &str) -> &str {
    s.trim_start_matches('\n')
}

/// (reasoning, answer) of a thinking reply; while it streams, a tail that could
/// begin a marker is held back. Upstream: `splitThinking`
/// (reply_text.zig:53).
pub fn split_thinking(full: &str, finished: bool, m: Markers) -> (String, String) {
    let mut text = full;
    if !m.open.is_empty() && !text.starts_with(m.open) {
        if let Some(start) = find(text, m.open) {
            if start > 0 {
                let mut prefix = &text[..start];
                let hold = partial_tag(prefix, m.open);
                prefix = &prefix[..prefix.len() - hold]; // a stray partial opener
                let (reasoning, answer) = split_thinking(&text[start..], finished, m);
                return (reasoning, format!("{}{}", prefix, answer));
            }
        }
        if !finished {
            let mut held = partial_tag(text, m.open).max(partial_tag(text, m.close));
            for &(opener, _) in CALLS.iter() {
                held = held.max(partial_tag(text, opener));
            }
            return (String::new(), text[..text.len() - held].to_string());
        }
        return (String::new(), text.to_string());
    }
    if !m.open.is_empty() {
        text = trim_newlines(&text[m.open.len()..]);
    } else if text.starts_with(THINK_OPEN) {
        text = trim_newlines(&text[THINK_OPEN.len()..]);
    } else if !finished && THINK_OPEN.starts_with(text) {
        return (String::new(), String::new()); // held while the opener may still come
    }
    if let Some(end) = find(text, m.close) {
        return (
            text[..end].to_string(),
            trim_newlines(&text[end + m.close.len()..]).to_string(),
        );
    }
    let mut call: Option<usize> = None;
    for &(opener, _) in CALLS.iter() {
        if let Some(at) = find(text, opener) {
            call = Some(call.map_or(at, |c: usize| c.min(at)));
        }
    }
    if let Some(at) = call {
        // A call written before the block closes: held while it may still close,
        // the answer if the reply ended.
        if !finished {
            return (text[..at].to_string(), String::new());
        }
        for &(opener, closer) in CALLS.iter() {
            if text[at..].starts_with(opener) && find(&text[at..], closer).is_some() {
                return (text[..at].to_string(), text[at..].to_string());
            }
        }
        return (text.to_string(), String::new());
    }
    let mut held = 0;
    if !finished {
        held = partial_tag(text, m.close);
        for &(opener, _) in CALLS.iter() {
            held = held.max(partial_tag(text, opener));
        }
    }
    (text[..text.len() - held].to_string(), String::new())
}

/// Each call opener's payload lead: Gemma 4's `call:`/`:`, DSML's invoke;
/// the other openers have none. Upstream: `leads` (reply_text.zig:31).
const CALL_LEADS: [&[&str]; 6] = [
    &[],
    &["call:", ":"],
    &["<\u{ff5c}DSML\u{ff5c}invoke"],
    &[],
    &["<\u{ff5c}DSML\u{ff5c} invoke"],
    &["<\u{ff5c}DSML\u{ff5c}invoke"],
];

/// Whether the text after an opener is a call's payload, may still become
/// one, or is prose that names the opener. Upstream: `payloadOf`
/// (reply_text.zig:39).
fn payload_of(rest: &str, which: usize, finished: bool) -> u8 {
    // 0 call, 1 wait, 2 prose
    let leads = CALL_LEADS[which];
    if leads.is_empty() {
        return 0;
    }
    let body = rest.trim_start_matches([' ', '\t', '\r', '\n']);
    for lead in leads {
        if body.starts_with(lead) {
            return 0;
        }
    }
    if !finished {
        for lead in leads {
            if lead.starts_with(body) {
                return 1;
            }
        }
    }
    2
}

/// `hideToolCalls` into a fresh string for openers `o`; text without a call
/// block is a copy of `text`. Upstream: `hideInto` (reply_text.zig:232).
pub(crate) fn hide_into(text: &str, finished: bool, defer_closed: bool) -> String {
    let mut out = String::new();
    let mut pos: usize = 0;
    let mut search: usize = 0;
    let mut code = crate::reply_code::Scanner::default();
    let mut next: [Option<usize>; 6] = std::array::from_fn(|i| find_tag(text, 0, CALLS[i].0));
    loop {
        let mut start: Option<usize> = None;
        let mut which = 0usize;
        for (i, &(opener, _)) in CALLS.iter().enumerate() {
            if next[i].is_some_and(|n| n < search) {
                next[i] = find_tag(text, search, opener);
            }
            if let Some(at) = next[i] {
                if start.is_none_or(|s| at < s) {
                    start = Some(at);
                    which = i;
                }
            }
        }
        let Some(start) = start else {
            let tail = &text[pos..];
            let mut held = 0usize;
            if !finished {
                let scan_at = text.len().min(pos.max(search));
                let scan = &text[scan_at..];
                for &(opener, _) in CALLS.iter() {
                    held = held.max(partial_tag(scan, opener));
                }
            }
            if pos == 0 {
                return text[..text.len() - held].to_string();
            }
            out.push_str(&tail[..tail.len() - held]);
            return out;
        };
        let status = code.check(text.as_bytes(), start, finished);
        if let crate::reply_code::Status::Skip(skip) = status {
            search = skip;
            continue;
        }
        let after = start + CALLS[which].0.len();
        let decision = if matches!(status, crate::reply_code::Status::Pending) {
            1
        } else {
            payload_of(&text[after..], which, finished)
        };
        match decision {
            0 => {}
            1 => {
                if pos == 0 {
                    return text[..start].to_string();
                }
                out.push_str(&text[pos..start]);
                return out;
            }
            _ => {
                search = after;
                continue;
            }
        }
        out.push_str(&text[pos..start]);
        let Some(end) = find_tag(text, after, CALLS[which].1) else {
            // a finished reply's envelope that never closed is text, as
            // tool_parse.parse keeps it in the content
            if finished {
                out.push_str(&text[start..]);
            }
            return out;
        };
        // Final parsing may retain this envelope, so later prose must not
        // overtake it.
        if defer_closed {
            return out;
        }
        pos = end + CALLS[which].1.len();
        search = pos;
        code.jump_to(pos);
    }
}

/// Hides tool-call blocks and partial opening tags while streaming, so calls
/// arrive as deltas instead. Upstream: `hideToolCalls` (reply_text.zig:226).
pub fn hide_tool_calls(text: &str, finished: bool) -> String {
    hide_into(text, finished, false)
}

/// `hideInto` with `defer_closed`: a streamed reply stops at the first closed
/// envelope so final parsing decides whether later prose may follow it.
pub fn hide_tool_calls_deferred(text: &str, finished: bool) -> String {
    hide_into(text, finished, true)
}

/// With tools, a stream holds trailing whitespace back until more text
/// comes: a reply with a call does not show it. Upstream: `heldBack`
/// (reply_text.zig:294).
pub fn held_back(text: &str, tools: bool) -> &str {
    if tools && py_lstrip(text).len() != text.len() {
        return &text[..0];
    }
    if tools {
        &text[..py_rstrip(text).len()]
    } else {
        text
    }
}

/// Prose safe to send before final parsing settles the first hidden closed
/// envelope. Upstream: `finishedProse` (reply_text.zig:301).
pub fn finished_prose(text: &str) -> String {
    if py_lstrip(text).len() != text.len() {
        return String::new();
    }
    let prose = hide_into(text, true, true);
    if prose.len() != text.len() {
        prose[..py_rstrip(&prose).len()].to_string()
    } else {
        prose
    }
}

/// A reply max_tokens cut inside a call it returns: the open envelope is
/// that call, not text (#1238). Upstream: `cutProse` (reply_text.zig:310).
pub fn cut_prose(text: &str) -> String {
    let prose = hide_tool_calls(text, false);
    if prose.len() != text.len() {
        prose[..py_rstrip(&prose).len()].to_string()
    } else {
        prose
    }
}

/// A thinking reply's reasoning tokens: through its close, else all of them.
/// Upstream: `reasoningCount` (reply_text.zig:182).
pub fn reasoning_count(tokens: &[u32], think_end: Option<u32>) -> usize {
    let Some(end) = think_end else { return 0 };
    match tokens.iter().position(|&t| t == end) {
        Some(i) => i + 1,
        None => tokens.len(),
    }
}

/// Python's `s[n:]` with `n` counted in characters.
/// Upstream: `afterChars` (reply_text.zig:188).
pub fn after_chars(s: &str, n: usize) -> &str {
    let mut seen: usize = 0;
    for (i, b) in s.bytes().enumerate() {
        if b & 0xc0 == 0x80 {
            continue;
        }
        if seen == n {
            return &s[i..];
        }
        seen += 1;
    }
    ""
}

/// Upstream: `charCount` (reply_text.zig:199).
pub fn char_count(s: &str) -> usize {
    s.bytes().filter(|&b| b & 0xc0 != 0x80).count()
}

/// Python's `str.strip()` for the whitespace replies hold.
/// Upstream: `pyStrip` (reply_text.zig:206).
pub fn py_strip(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut start: usize = 0;
    let mut end = bytes.len();
    while start < end {
        let n = space_at(s, start);
        if n == 0 {
            break;
        }
        start += n;
    }
    while end > start {
        let mut back: usize = 1;
        while back < 4 && end - back > start && bytes[end - back] & 0xc0 == 0x80 {
            back += 1;
        }
        if space_at(&s[..end], end - back) != back {
            break;
        }
        end -= back;
    }
    &s[start..end]
}

/// `str.lstrip()`. Upstream: `pyLstrip` (reply_text.zig:224).
pub fn py_lstrip(s: &str) -> &str {
    let stripped = py_strip(s);
    let start = stripped.as_ptr() as usize - s.as_ptr() as usize;
    &s[start..]
}

/// `str.rstrip()`. Upstream: `pyRstrip` (reply_text.zig:229).
pub fn py_rstrip(s: &str) -> &str {
    let stripped = py_strip(s);
    if stripped.is_empty() {
        return "";
    }
    let start = stripped.as_ptr() as usize - s.as_ptr() as usize;
    &s[..start + stripped.len()]
}

/// Python's `\s` on one byte. Upstream: `isSpaceByte` (reply_text.zig:236).
pub fn is_space_byte(ch: u8) -> bool {
    ch == b' ' || (0x09..=0x0d).contains(&ch) || (0x1c..=0x1f).contains(&ch)
}

/// The whitespace at `i`: its UTF-8 length when the codepoint is Python's
/// `\s`, else 0. Upstream: `spaceAt` (reply_text.zig:240).
pub fn space_at(s: &str, i: usize) -> usize {
    let bytes = s.as_bytes();
    let c = bytes[i];
    if c == b' ' || (0x09..=0x0d).contains(&c) || (0x1c..=0x1f).contains(&c) {
        return 1;
    }
    if c < 0x80 {
        return 0;
    }
    let n = match std::str::from_utf8(&bytes[i..]) {
        Ok(rest) => rest.chars().next().map_or(0, |ch| ch.len_utf8()),
        Err(e) => {
            if e.valid_up_to() == 0 {
                return 0;
            }
            let ch = std::str::from_utf8(&bytes[i..i + e.valid_up_to()])
                .ok()
                .and_then(|r| r.chars().next());
            ch.map_or(0, |c| c.len_utf8())
        }
    };
    if i + n > bytes.len() || n == 0 {
        return 0;
    }
    let cp = match std::str::from_utf8(&bytes[i..i + n])
        .ok()
        .and_then(|r| r.chars().next())
    {
        Some(c) => c as u32,
        None => return 0,
    };
    match cp {
        0x85 | 0xa0 | 0x1680 | 0x2000..=0x200a | 0x2028 | 0x2029 | 0x202f | 0x205f | 0x3000 => n,
        _ => 0,
    }
}

/// Request stop strings: the visible text ends before the first, and a possible
/// start is held while streaming. Upstream: `Stops` (reply_text.zig:254 and
/// the synced reply_stops.zig).
pub struct Stops<'a> {
    pub strings: &'a [&'a str],
}

/// A resuming scan's progress: where the text stopped, what was searched,
/// and the bytes the tail held back on the last chunk (a stop may start
/// inside them). Upstream: `Stops.Scan` (reply_stops.zig:10).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scan {
    pub at: Option<usize>,
    pub scanned: usize,
    pub held: usize,
}

impl<'a> Stops<'a> {
    /// Upstream: `visible` (reply_text.zig:257).
    pub fn visible<'t>(&self, text: &'t str, partial: bool) -> &'t str {
        let mut first: Option<usize> = None;
        for &stop in self.strings {
            if let Some(at) = find(text, stop) {
                first = Some(first.map_or(at, |f: usize| f.min(at)));
            }
        }
        if let Some(at) = first {
            return &text[..at];
        }
        if !partial {
            return text;
        }
        let mut held: usize = 0;
        for &stop in self.strings {
            let mut size: usize = 1;
            while size < stop.len() && size <= text.len() {
                if text.as_bytes().ends_with(&stop.as_bytes()[..size]) {
                    held = held.max(size);
                }
                size += 1;
            }
        }
        &text[..text.len() - held]
    }

    /// The first stop the text holds, ties in request order.
    /// Upstream: `matched` (reply_text.zig:275).
    pub fn matched(&self, text: &str) -> Option<&'a str> {
        let mut best: Option<usize> = None;
        let mut which: &str = "";
        for &stop in self.strings {
            if let Some(at) = find(text, stop) {
                if best.is_none_or(|b: usize| at < b) {
                    best = Some(at);
                    which = stop;
                }
            }
        }
        if best.is_some() { Some(which) } else { None }
    }

    /// Tokens the engine's stop check decodes: the longest stop's bytes plus 8
    /// (a token may carry one byte).
    /// Upstream: `tail` (reply_stops.zig:76, the synced form; it counted
    /// characters when first ported).
    pub fn tail(&self) -> usize {
        let mut longest = 0;
        for &stop in self.strings {
            longest = longest.max(stop.len());
        }
        longest + 8
    }

    /// The resumable form of [`Stops::visible`] over a buffer that only grows:
    /// each search resumes where the last chunk left it.
    /// Upstream: `visibleScan` (reply_stops.zig:26) and its `Scan`
    /// (reply_stops.zig:10).
    pub fn visible_scan<'t>(&self, text: &'t str, partial: bool, scan: &mut Scan) -> &'t str {
        if let Some(at) = scan.at {
            if at <= text.len() {
                return &text[..at];
            }
        }
        let mut longest: usize = 1;
        for &stop in self.strings {
            longest = longest.max(stop.len());
        }
        // a stop can start this far inside what was searched, plus inside
        // whatever the tail held
        let from = scan
            .scanned
            .min(text.len())
            .saturating_sub(longest - 1)
            .saturating_sub(scan.held);
        let mut first: Option<usize> = None;
        for &stop in self.strings {
            if let Some(at) = find(&text[from..], stop) {
                let at = at + from;
                first = Some(first.map_or(at, |f: usize| f.min(at)));
            }
        }
        if let Some(at) = first {
            scan.at = Some(at);
            return &text[..at];
        }
        scan.scanned = text.len();
        scan.held = if partial { self.tail_held(text) } else { 0 };
        if !partial {
            return text;
        }
        &text[..text.len() - self.tail_held(text)]
    }

    /// Suffix bytes a stream must hold: the longest tail that could still grow
    /// into a stop. Upstream: `tailHeld` (reply_stops.zig:46).
    fn tail_held(&self, text: &str) -> usize {
        let mut held: usize = 0;
        for &stop in self.strings {
            let mut size: usize = 1;
            while size < stop.len() && size <= text.len() {
                if text.as_bytes().ends_with(&stop.as_bytes()[..size]) {
                    held = held.max(size);
                }
                size += 1;
            }
        }
        held
    }
}

const HARMONY_FINAL: &str = "<|channel|>final<|message|>";
const HARMONY_ANALYSIS: &str = "<|channel|>analysis<|message|>";
const HARMONY_ENDS: [&str; 4] = ["<|return|>", "<|end|>", "<|call|>", "<|start|>"];

fn cut_at<'a>(s: &'a str, marker: &str) -> &'a str {
    match find(s, marker) {
        Some(i) => &s[..i],
        None => s,
    }
}

/// Harmony's final content and optional analysis reasoning.
///
/// Upstream: `reply_text.zig:323  pub const Harmony`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Harmony<'a> {
    pub content: &'a str,
    pub reasoning: Option<&'a str>,
}

/// Harmony's final and analysis channels; other text passes unchanged.
///
/// Upstream: `reply_text.zig:326  pub fn parseHarmony`.
pub fn parse_harmony(text: &str) -> Harmony<'_> {
    if find(text, "<|channel|>").is_none() {
        return Harmony {
            content: text,
            reasoning: None,
        };
    }
    let mut reasoning = None;
    if let Some(i) = find(text, HARMONY_ANALYSIS) {
        let mut r = &text[i + HARMONY_ANALYSIS.len()..];
        r = cut_at(r, HARMONY_FINAL);
        for e in HARMONY_ENDS {
            r = cut_at(r, e);
        }
        reasoning = Some(r);
    }
    let Some(f) = find(text, HARMONY_FINAL) else {
        return Harmony {
            content: "",
            reasoning,
        };
    };
    let mut content = &text[f + HARMONY_FINAL.len()..];
    for e in HARMONY_ENDS {
        content = cut_at(content, e);
    }
    Harmony { content, reasoning }
}

/// The part of partly decoded output that should stream.
///
/// Upstream: `reply_text.zig:342  pub fn streamingVisible`.
pub fn streaming_visible(text: &str) -> &str {
    if find(text, "<|channel|>").is_none() {
        return text;
    }
    parse_harmony(text).content
}

/// The trailing tokens that are the model's own end tokens, off the reply.
/// Upstream: `stripTrailing` (reply_text.zig:194).
pub fn strip_trailing<'t>(tokens: &'t [u32], stops: &[u32]) -> &'t [u32] {
    let mut end = tokens.len();
    while end > 0 && stops.contains(&tokens[end - 1]) {
        end -= 1;
    }
    &tokens[..end]
}

/// Decodes only new tokens with the previous chunk as context, so characters
/// split across tokens stay whole. Upstream: `Incremental`
/// (reply_text.zig:296).
#[derive(Default)]
pub struct Incremental {
    tokens: Vec<u32>,
    text: String,
    prefix: usize,
    read: usize,
}

impl Incremental {
    /// Upstream: `extend` (reply_text.zig:302) — `decode` yields the text of a
    /// token slice; only whole new characters append to the stream.
    pub fn extend<F>(&mut self, more: &[u32], decode: F) -> &str
    where
        F: Fn(&[u32]) -> String,
    {
        self.tokens.extend_from_slice(more);
        let before = decode(&self.tokens[self.prefix..self.read]);
        let after = decode(&self.tokens[self.prefix..]);
        let nb = char_count(&before);
        if char_count(&after) > nb && !after.ends_with("\u{fffd}") {
            self.text.push_str(after_chars(&after, nb));
            self.prefix = self.read;
            self.read = self.tokens.len();
        }
        &self.text
    }

    /// A character is still split across tokens, so streaming waits for the
    /// rest. Upstream: `pending` (reply_text.zig:316).
    pub fn pending(&self) -> bool {
        !self.tokens.is_empty() && self.read < self.tokens.len()
    }

    /// Every token the decoder holds (the finished event's reads).
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

#[cfg(test)]
const PLAN_INPUT: &str = "plan</think>\n\nHi";
#[cfg(test)]
const HIDE_INPUT: &str = "a <tool_call>x</tool_call>b<tool";
#[cfg(test)]
const REPLY_INPUT: &str = "<think>\nPlan.\n</think>\n\nDone.";
#[cfg(test)]
const TAIL_INPUT: &str = "Plan.\n</think>\n\nDone.";

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors reply_text.zig:321 "splits and holds".
    #[test]
    fn trailing_end_tokens_strip() {
        // Mirrors reply_text.zig:194's shape: every trailing eos off
        assert_eq!(strip_trailing(&[1, 2, 7, 7], &[7]), &[1, 2]);
        assert_eq!(strip_trailing(&[7, 7], &[7]), &[] as &[u32]);
        assert_eq!(strip_trailing(&[1, 7, 2, 7], &[7]), &[1, 7, 2]);
        assert_eq!(strip_trailing(&[], &[7]), &[] as &[u32]);
        // The stop strings never strip tokens: only the model's own end
        assert_eq!(strip_trailing(&[1, 2], &[7]), &[1, 2]);
    }

    #[test]
    fn splits_and_holds() {
        let s = split_thinking(PLAN_INPUT, true, THINK_MARKERS);
        assert_eq!(s.0, "plan");
        assert_eq!(s.1, "Hi");
        let held = split_thinking("plan</thi", false, THINK_MARKERS);
        assert_eq!(held.0, "plan");
        let hidden = hide_tool_calls(HIDE_INPUT, false);
        assert_eq!(hidden, "a b");
        let stops = Stops { strings: &["END"] };
        assert_eq!(stops.visible("abEN", true), "ab");
        assert_eq!(py_strip(" \u{3000}x\u{a0}\n"), "x");
        assert_eq!(after_chars("h\u{e9}lo", 2), "lo");
    }

    /// Mirrors reply_text.zig:337: a reply that writes its own think opener
    /// keeps the tag out of its reasoning.
    #[test]
    fn a_reply_writing_its_own_opener_keeps_the_tag_out() {
        let reply = REPLY_INPUT;
        let mut sent = String::new();
        for n in 1..=reply.len() {
            let s = split_thinking(&reply[..n], false, THINK_MARKERS);
            assert!(!s.0.contains('<'), "reasoning at {}: {:?}", n, s.0);
            assert!(s.0.starts_with(&sent), "monotonic at {}", n);
            sent = s.0;
        }
        let tail = TAIL_INPUT;
        for text in [reply, tail] {
            let s = split_thinking(text, true, THINK_MARKERS);
            assert_eq!(s.0, "Plan.\n");
            assert_eq!(s.1, "Done.");
        }
    }

    #[test]
    fn a_resuming_scan_finds_and_holds_the_same_visible_prefix() {
        // upstream reply_stops.zig:83's test (its second half, the split
        // scan, awaits `split_thinking_at`)
        let strings: [&str; 2] = ["END OF ANSWER", "STOP"];
        let stops = Stops { strings: &strings };
        let reply = "some prose STO being written and more prose then END OF ANSWER and the rest";
        let mut scan = Scan::default();
        for n in 0..=reply.len() {
            let text = &reply[..n];
            let got = stops.visible_scan(text, true, &mut scan);
            let want = stops.visible(text, true);
            assert_eq!(want, got, "at {n}");
        }
        assert!(scan.at.is_some());
        // no stops: both agree everywhere
        let empty: [&str; 0] = [];
        let no_stops = Stops { strings: &empty };
        let mut scan = Scan::default();
        for n in 0..=reply.len() {
            let text = &reply[..n];
            assert_eq!(
                no_stops.visible(text, true),
                no_stops.visible_scan(text, true, &mut scan)
            );
        }
    }

    #[test]
    fn a_resuming_scan_tracks_and_re_searches_its_held_back_suffix() {
        // upstream reply_stops.zig:116's test
        let strings: [&str; 1] = ["END OF ANSWER"];
        let stops = Stops { strings: &strings };
        let mut scan = Scan::default();
        // "END" at the tail is a proper prefix of the stop: three bytes held
        stops.visible_scan("reply END", true, &mut scan);
        assert_eq!(scan.held, 3);
        // the held prefix grows with the text
        stops.visible_scan("reply END OF", true, &mut scan);
        assert_eq!(scan.held, 6);
        // a stop completing across the held boundary is found at its true position
        let full = "reply END OF ANSWER and the rest";
        assert_eq!(stops.visible_scan(full, true, &mut scan), "reply ");
        assert_eq!(scan.at, Some(6));
        // every streamed split agrees with a fresh scan, overlapping held
        // prefixes included
        let strings2: [&str; 2] = ["HALT NOW", "HALT"];
        let stops2 = Stops { strings: &strings2 };
        let reply = "prose HALT and HALT NOW together";
        let mut scan2 = Scan::default();
        for n in 0..=reply.len() {
            let text = &reply[..n];
            assert_eq!(
                stops2.visible(text, true),
                stops2.visible_scan(text, true, &mut scan2),
                "at {n}"
            );
        }
        // with partial=false nothing is held
        let mut scan3 = Scan::default();
        stops.visible_scan("reply END", false, &mut scan3);
        assert_eq!(scan3.held, 0);
    }
}
