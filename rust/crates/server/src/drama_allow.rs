//! Opt-in speech control filtering; callers own the arena used for changed input.
//!
//! Port of `zig/src/server/drama_allow.zig` (220 lines). The embedded
//! `drama_cues.txt` vocabulary is inlined as two tables below. The port's
//! normalization uses the core template's lowercase and whitespace tables;
//! NFC composition of decomposed input is not available without the
//! tokenizer's Unicode tables (documented gap).

use std::borrow::Cow;

/// Upstream: `Policy` (drama_allow.zig:8).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Policy {
    pub list: String,
}

/// The policy cannot be parsed: brackets or invalid UTF-8.
///
/// Upstream: `error{InvalidControl}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidControl;

impl std::fmt::Display for InvalidControl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidControl")
    }
}

impl std::error::Error for InvalidControl {}

/// Upstream: `parse` (drama_allow.zig:12).
pub fn parse(list: &str) -> Result<Policy, InvalidControl> {
    if list.contains('[') || list.contains(']') {
        return Err(InvalidControl);
    }
    Ok(Policy {
        list: list.trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n')).to_string(),
    })
}

const MAX_CONTROL: usize = 120;
const SCOPED_TAGS: [&str; 7] = [
    "whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful",
];

const CUES: [&str; 84] = ["happy","sad","angry","excited","calm","nervous","confident","surprised","satisfied","delighted","scared","worried","upset","frustrated","depressed","empathetic","embarrassed","disgusted","moved","proud","relaxed","grateful","curious","sarcastic","disdainful","unhappy","anxious","hysterical","indifferent","uncertain","doubtful","confused","disappointed","regretful","guilty","ashamed","jealous","envious","hopeful","optimistic","pessimistic","nostalgic","lonely","bored","contemptuous","sympathetic","compassionate","determined","resigned","sighs","sighing","laughs","laugh","laughing","laughter","chuckling","gasps","gasping","pause","break","breath","hesitates","coughs","throat","groaning","panting","yawning","sobbing","crying","snoring","smile","whispering","whisper","shouting","screaming","softly","soft","quiet","loudly","slow","fast","emphasis","forceful","hurry"];
const MODIFIERS: [&str; 20] = ["a","and","as","slightly","very","extremely","with","in","tone","voice","small","long","heavy","shaky","clears","clear","audience","background","crowd","bright"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    Cue,
    Modifier,
}

fn vocabulary(word: &str) -> Option<Section> {
    if CUES.contains(&word) {
        return Some(Section::Cue);
    }
    if MODIFIERS.contains(&word) {
        return Some(Section::Modifier);
    }
    None
}

/// Upstream: `filter` (drama_allow.zig:34).
pub fn filter<'a>(policy: Option<&Policy>, input: &'a str) -> Cow<'a, str> {
    let Some(active) = policy else {
        return Cow::Borrowed(input);
    };
    let mut names: Vec<String> = Vec::new();
    for part in active.list.split(',') {
        let name = normalize(part);
        if !name.is_empty() {
            names.push(name);
        }
    }
    filter_names(input, &names)
}

fn filter_names<'a>(input: &'a str, names: &[String]) -> Cow<'a, str> {
    let bytes = input.as_bytes();
    let mut out = String::new();
    let mut done = 0usize;
    let mut stacked: Option<usize> = None;
    let mut text_until = 0usize;
    let mut closes: Option<Vec<usize>> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let tag = tag_at(&bytes[i..]);
        if tag > 0 {
            out.push_str(&input[done..i]);
            done = drop(&mut out, input, i + tag);
            i = done;
            continue;
        }
        let end = if i < text_until {
            None
        } else {
            candidate_at(input, i, stacked)
        };
        let Some(end) = end else {
            if i >= text_until && bytes[i] == b'[' {
                let close = close_of(input, &mut closes, i);
                if close < input.len() {
                    text_until = close + 1;
                }
            }
            i += 1;
            while i < bytes.len() && bytes[i] & 0xc0 == 0x80 {
                i += 1;
            }
            continue;
        };
        stacked = Some(end);
        let inner = &input[i + 1..end - 1];
        let name = normalize(&untagged(inner));
        let listed = names.contains(&name);
        if listed && name != inner {
            out.push_str(&input[done..i]);
            out.push('[');
            out.push_str(&name);
            out.push(']');
            done = end;
            i = done;
        } else if !listed && is_control(&name) {
            out.push_str(&input[done..i]);
            done = drop(&mut out, input, end);
            i = done;
        } else {
            let close = close_of(input, &mut closes, i);
            text_until = if close < input.len() { close + 1 } else { end };
            stacked = Some(text_until);
            i += 1;
            while i < bytes.len() && bytes[i] & 0xc0 == 0x80 {
                i += 1;
            }
        }
    }
    if done == 0 {
        return Cow::Borrowed(input);
    }
    out.push_str(&input[done..]);
    Cow::Owned(out)
}

fn close_of(input: &str, closes: &mut Option<Vec<usize>>, i: usize) -> usize {
    if closes.is_none() {
        *closes = Some(matching(input));
    }
    closes.as_ref().unwrap()[i]
}

fn matching(input: &str) -> Vec<usize> {
    let mut closes = vec![input.len(); input.len()];
    let mut open: Vec<usize> = Vec::new();
    for (k, c) in input.bytes().enumerate() {
        if c == b'[' {
            open.push(k);
        } else if c == b']' {
            if let Some(start) = open.pop() {
                closes[start] = k;
            }
        }
    }
    closes
}

/// Lowercase, whitespace-collapse and trim the trailing punctuation of a
/// control phrase. Upstream: `normalize` (drama_allow.zig:133).
fn normalize(text: &str) -> String {
    let lowered = tensorfold_core::template::unicode::lower(text.as_bytes());
    let lowered = String::from_utf8(lowered).unwrap_or_default();
    let mut out = String::new();
    let mut space = false;
    for ch in lowered.chars() {
        if tensorfold_core::template::unicode::is_space(ch as u32) {
            space = !out.is_empty();
            continue;
        }
        if space {
            out.push(' ');
        }
        space = false;
        out.push(ch);
    }
    loop {
        if let Some(last) = out.chars().next_back() {
            if "!?. ".contains(last) {
                out.pop();
                continue;
            }
            if last == '\u{2026}' {
                out.pop();
                continue;
            }
        }
        break;
    }
    out
}

/// Upstream: `isControl` (drama_allow.zig:157).
fn is_control(name: &str) -> bool {
    let mut cue = false;
    for word in name.split([' ', ',', '-']) {
        if word.is_empty() {
            continue;
        }
        match vocabulary(word) {
            None => return false,
            Some(Section::Cue) => cue = true,
            Some(Section::Modifier) => {}
        }
    }
    cue
}

/// Upstream: `candidateAt` (drama_allow.zig:168).
fn candidate_at(input: &str, i: usize, stacked: Option<usize>) -> Option<usize> {
    let bytes = input.as_bytes();
    if bytes[i] != b'[' {
        return None;
    }
    if i > 0 && stacked != Some(i) {
        let before = input[..i].chars().next_back()?;
        if before == ']' || before == '_' || before == '`' {
            return None;
        }
        if before.is_alphanumeric() {
            return None;
        }
    }
    let bound = input.len().min(i + MAX_CONTROL);
    let rel = input[i..bound].find(']')?;
    let end = i + rel + 1;
    if end < input.len() && bytes[end] == b'(' {
        return None;
    }
    Some(end)
}

/// Upstream: `tagAt` (drama_allow.zig:188).
fn tag_at(bytes: &[u8]) -> usize {
    if bytes.is_empty() || bytes[0] != b'<' {
        return 0;
    }
    let open = if bytes.len() > 1 && bytes[1] == b'/' { 2 } else { 1 };
    for tag in SCOPED_TAGS {
        let close = open + tag.len();
        if bytes.len() > close
            && bytes[close] == b'>'
            && bytes[open..close].eq_ignore_ascii_case(tag.as_bytes())
        {
            return close + 1;
        }
    }
    0
}

/// Upstream: `untagged` (drama_allow.zig:200).
fn untagged(inner: &str) -> String {
    if !inner.contains('<') {
        return inner.to_string();
    }
    let bytes = inner.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let n = tag_at(&bytes[i..]);
        if n == 0 {
            out.push(bytes[i]);
            i += 1;
        } else {
            i += n;
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| inner.to_string())
}

/// Upstream: `drop` (drama_allow.zig:212).
fn drop(out: &mut String, input: &str, end: usize) -> usize {
    let bytes = input.as_bytes();
    let mut after = end;
    while after < bytes.len() && bytes[after].is_ascii_whitespace() {
        after += 1;
    }
    let mut before = out.len();
    while before > 0 && out.as_bytes()[before - 1].is_ascii_whitespace() {
        before -= 1;
    }
    if before == 0 {
        out.clear();
        return after;
    }
    let lines_before = out[before..].matches('\n').count();
    if input[end..after].matches('\n').count() > lines_before {
        out.truncate(before);
        return end;
    }
    if before < out.len() {
        after
    } else {
        end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `drama_allow.zig:203  test "allowed controls accepts normalized
    /// open vocabulary and rejects brackets or invalid UTF-8"`.
    #[test]
    fn allowed_controls_accepts_normalized_open_vocabulary_and_rejects_brackets() {
        for name in [
            "unknown", "Sighs", "gentle robot", "low-pitched", "two  words", "two\twords",
            "CAFÉ!", ",sighs,,",
        ] {
            assert!(parse(name).is_ok(), "{name}");
        }
        for bad in ["[sighs]", "sighs]"] {
            assert_eq!(parse(bad), Err(InvalidControl));
        }
    }

    /// Upstream: `drama_allow.zig:211  test "allowed controls off returns
    /// identical input without allocating"`.
    #[test]
    fn allowed_controls_off_returns_identical_input_without_allocating() {
        let input = "[unknown] <sighs>你好</sighs> [unclosed";
        let result = filter(None, input);
        assert_eq!(result, input);
        assert!(matches!(result, Cow::Borrowed(_)));
        let policy = parse("sighs").unwrap();
        assert_eq!(filter(Some(&policy), "Hi [laughs] there"), "Hi there");
        assert_eq!(filter(Some(&policy), "Hi [sighs]"), "Hi [sighs]");
    }

    /// Upstream: `drama_allow_golden_test.zig:5  test "delivery controls match
    /// synthetic goldens"`.
    #[test]
    fn delivery_controls_match_synthetic_goldens() {
        let policy = parse("sad,whispering").unwrap();
        let cases: [(&str, &str); 32] = [
            ("", ""),
            ("[Pleased!] It works.", "[Pleased!] It works."),
            ("It [PLEASED] works.", "It [PLEASED] works."),
            ("It [ softly,\tsighing ] works.", "It works."),
            ("[Sad] Hi [ WHISPERING! ] there.", "[sad] Hi [whispering] there."),
            ("[nervous][sighing] I miss you [a] lot.", "I miss you [a] lot."),
            ("<WHISPER>Go on</Whisper> <soft>now</soft>.", "Go on now."),
            ("Meet [someone] on [Tuesday].", "Meet [someone] on [Tuesday]."),
            ("As [see note 3] says.", "As [see note 3] says."),
            (
                "Read [sighs](http://example.test).",
                "Read [sighs](http://example.test).",
            ),
            (
                "Use x[i], a[pause] and m[1][sighs].",
                "Use x[i], a[pause] and m[1][sighs].",
            ),
            (
                "Write `[pleased]` before a line.",
                "Write `[pleased]` before a line.",
            ),
            ("A [softly and unclosed", "A [softly and unclosed"),
            ("Two  spaces [1]\n\nstay.", "Two  spaces [1]\n\nstay."),
            ("[note <SOFT>quietly</SOFT>] stays.", "[note quietly] stays."),
            ("[<soft>Whispering</soft>] Hi.", "[whispering] Hi."),
            ("[see [sighs] <fast>now</fast>] ok", "[see [sighs] now] ok"),
            (
                "[see [note] [sighs] <soft>x</soft>] stays. [sighs] Go.",
                "[see [note] [sighs] x] stays. Go.",
            ),
            ("[see [note] [sighs] Go.", "[see [note] Go."),
            (
                "Hi [sighs] there, [pleased]\n\nnext. ¶ [sighs] On.",
                "Hi there, [pleased]\n\nnext. ¶ On.",
            ),
            ("Hi\n[sighs]\nthere word [sighs].", "Hi\nthere word ."),
            (" \t [sighs] Hi", "Hi"),
            ("你好[sighs]世界", "你好[sighs]世界"),
            ("[WHISpering\u{a0}!] café", "[whispering] café"),
            ("end [sighs]", "end "),
            (
                "[unknown] [whispering][sighs][sad]",
                "[unknown] [whispering][sad]",
            ),
            ("a]b>c[unfinished", "a]b>c[unfinished"),
            ("<unknown>text</unknown>", "<unknown>text</unknown>"),
            ("[sighs [laughs] tail", "[sighs [laughs] tail"),
            (
                "[very very very very very very very very very very very very very very very very very very very very very very very very calm] text",
                "[very very very very very very very very very very very very very very very very very very very very very very very very calm] text",
            ),
            ("x[note [sighs] tail]", "x[note [sighs] tail]"),
            (
                "[note note note note note note note note note note note note note note note note note note note note note note note note note note [sighs] tail] text",
                "[note note note note note note note note note note note note note note note note note note note note note note note note note note [sighs] tail] text",
            ),
        ];
        for (input, want) in cases {
            assert_eq!(filter(Some(&policy), input), want, "{input:?}");
        }
    }
}
