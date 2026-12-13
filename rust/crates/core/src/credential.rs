//! Arbitrarily nested percent encoding matched against original spans, for
//! containment and streaming redaction.
//!
//! Port of `zig/src/platform/credential.zig` (320 lines). The allocator
//! parameters become owning collections; Zig's explicit-stack matcher is
//! kept, with frames popped and pushed instead of borrowed in place.

use std::collections::HashMap;

/// One secret's match at a position.
///
/// Upstream: `credential.zig:5  pub const Match`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Match {
    pub secret_len: usize,
    pub prefix_len: usize,
    pub consumed: usize,
    pub hold: bool,
}

/// An original-text span.
///
/// Upstream: `credential.zig:6  pub const Span`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

/// A complete key of any length, or this many decoded prefix bytes, fails
/// containment.
///
/// Upstream: `credential.zig:8  pub const min_prefix`.
pub const MIN_PREFIX: usize = 4;
/// Fixed non-derived outward text for a withheld candidate; not the
/// redaction marker, which may itself be configured.
///
/// Upstream: `credential.zig:10  pub const withheld`.
pub const WITHHELD: &str = "[withheld]";

/// A key into the matcher's memo: a position and the byte wanted there.
///
/// Upstream: `credential.zig:21  const Key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    at: usize,
    byte: u8,
}

/// One byte's representations: the first endpoint and the rest.
///
/// Upstream: `credential.zig:22  const Result`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Result {
    first: Option<usize>,
    rest: Vec<usize>,
    partial: bool,
}

impl Result {
    fn len(&self) -> usize {
        usize::from(self.first.is_some()) + self.rest.len()
    }

    fn at(&self, index: usize) -> usize {
        if index == 0 {
            self.first.expect("a non-empty result")
        } else {
            self.rest[index - 1]
        }
    }
}

/// The endpoints gathered so far.
///
/// Upstream: `credential.zig:41  const Ends`.
#[derive(Clone, Debug, Default)]
struct Ends {
    first: Option<usize>,
    rest: Vec<usize>,
}

impl Ends {
    fn len(&self) -> usize {
        usize::from(self.first.is_some()) + self.rest.len()
    }

    fn at(&self, index: usize) -> usize {
        if index == 0 {
            self.first.expect("a non-empty ends")
        } else {
            self.rest[index - 1]
        }
    }
}

/// A nested decoding state.
///
/// Upstream: `credential.zig:52  const State`.
#[derive(Clone, Debug, Default)]
enum State {
    Percent(Percent),
    Encoded(Encoded),
    #[default]
    Finished,
}

/// The `%` expansion scan.
///
/// Upstream: `credential.zig:47  const Percent`.
#[derive(Clone, Copy, Debug, Default)]
struct Percent {
    scan: usize,
    two_index: usize,
}

/// The `%XX` expansion scan.
///
/// Upstream: `credential.zig:48  const Encoded`.
#[derive(Clone, Copy, Debug, Default)]
struct Encoded {
    pair: usize,
    percent_index: usize,
    high_index: usize,
}

/// One frame of the explicit decoding stack.
///
/// Upstream: `credential.zig:43  const Frame`.
#[derive(Clone, Debug)]
struct Frame {
    key: Key,
    ends: Ends,
    partial: bool,
    state: State,
}

/// A reusable matcher; memo entries retain every endpoint so nested escapes
/// and literal bytes stay alternatives.
///
/// Upstream: `credential.zig:13  pub const Matcher`.
#[derive(Debug)]
pub struct Matcher<'t> {
    text: &'t [u8],
    memo: HashMap<Key, Result>,
    states: Vec<usize>,
    next: Vec<usize>,
}

impl<'t> Matcher<'t> {
    /// A matcher over `text`.
    ///
    /// Upstream: `credential.zig:57  pub fn init`.
    pub fn new(text: &'t [u8]) -> Matcher<'t> {
        Matcher {
            text,
            memo: HashMap::new(),
            states: Vec::new(),
            next: Vec::new(),
        }
    }

    /// The longest full key or decoded-prefix match; an unfinished later
    /// encoding holds the suffix.
    ///
    /// Upstream: `credential.zig:70  pub fn secretAt`.
    pub fn secret_at(&mut self, start: usize, secrets: &[&[u8]]) -> Match {
        let mut found = Match::default();
        let mut hold = false;
        for secret in secrets {
            if secret.is_empty() {
                continue;
            }
            let matched = self.match_secret(start, secret);
            hold = hold || matched.hold;
            // Longest original span, then decoded prefix and key, regardless
            // of which key completes first.
            if matched.consumed > found.consumed
                || (matched.consumed == found.consumed
                    && (matched.prefix_len > found.prefix_len
                        || (matched.prefix_len == found.prefix_len
                            && matched.secret_len > found.secret_len)))
            {
                found = matched;
            }
        }
        found.hold = found.hold || hold;
        found
    }

    /// The leftmost-longest full occurrence of one secret at or after
    /// `start`.
    ///
    /// Upstream: `credential.zig:86  pub fn spanFrom`.
    pub fn span_from(&mut self, start: usize, secret: &[u8]) -> Option<Span> {
        if secret.is_empty() {
            return None;
        }
        let mut at = start;
        while at < self.text.len() {
            let matched = self.match_secret(at, secret);
            if matched.consumed > 0 {
                return Some(Span {
                    start: at,
                    end: at + matched.consumed,
                });
            }
            at += 1;
        }
        None
    }

    /// Upstream: `credential.zig:96  fn matchSecret`.
    fn match_secret(&mut self, start: usize, secret: &[u8]) -> Match {
        if start > self.text.len() {
            return Match::default();
        }
        self.states.clear();
        self.next.clear();
        self.states.push(start);
        let mut hold = false;
        for (matched_len, &wanted) in secret.iter().enumerate() {
            self.next.clear();
            let mut partial_byte = false;
            let states = std::mem::take(&mut self.states);
            for &at in &states {
                if at == self.text.len() {
                    hold = true;
                    continue;
                }
                if self.text[at] != b'%' {
                    if self.text[at] == wanted {
                        append_unique(&mut self.next, at + 1);
                    }
                    continue;
                }
                let decoded = self.decode(at, wanted);
                partial_byte = partial_byte || decoded.partial;
                hold = hold || decoded.partial;
                for index in 0..decoded.len() {
                    append_unique(&mut self.next, decoded.at(index));
                }
            }
            self.states = states;
            std::mem::swap(&mut self.states, &mut self.next);
            if self.states.is_empty() {
                // Unfinished decoding and a hex high nibble are partial; a
                // non-hex continuation is not.
                return Match {
                    secret_len: secret.len(),
                    prefix_len: matched_len + usize::from(partial_byte),
                    hold,
                    ..Match::default()
                };
            }
        }
        let mut consumed: usize = 0;
        for &end in &self.states {
            consumed = consumed.max(end - start);
        }
        Match {
            secret_len: secret.len(),
            prefix_len: secret.len(),
            consumed,
            hold,
        }
    }

    /// One byte's literal or `%XX` representations; nested dependencies use
    /// heap frames, not call recursion.
    ///
    /// Upstream: `credential.zig:135  fn decode`.
    fn decode(&mut self, at: usize, byte: u8) -> Result {
        let wanted = Key { at, byte };
        if let Some(cached) = self.memo.get(&wanted) {
            return cached.clone();
        }
        let mut work: Vec<Frame> = Vec::new();
        work.push(new_frame(self.text, wanted));
        'frames: while let Some(mut top) = work.pop() {
            match &mut top.state {
                State::Percent(state) => {
                    // S('%') = literal '%' | S('%') S('2') S('5'); each
                    // dependency strictly advances.
                    while state.scan < top.ends.len() {
                        let two_key = Key {
                            at: top.ends.at(state.scan),
                            byte: b'2',
                        };
                        let Some(two) = self.memo.get(&two_key) else {
                            work.push(top);
                            work.push(new_frame(self.text, two_key));
                            continue 'frames;
                        };
                        top.partial = top.partial || two.partial;
                        if state.two_index == two.len() {
                            state.scan += 1;
                            state.two_index = 0;
                            continue;
                        }
                        let five_key = Key {
                            at: two.at(state.two_index),
                            byte: b'5',
                        };
                        let Some(five) = self.memo.get(&five_key) else {
                            work.push(top);
                            work.push(new_frame(self.text, five_key));
                            continue 'frames;
                        };
                        top.partial = top.partial || five.partial;
                        for index in 0..five.len() {
                            add(&mut top.ends, five.at(index));
                        }
                        state.two_index += 1;
                    }
                    top.state = State::Finished;
                    work.push(top);
                }
                State::Encoded(state) => {
                    let percent_key = Key {
                        at: top.key.at,
                        byte: b'%',
                    };
                    let Some(percent) = self.memo.get(&percent_key) else {
                        work.push(top);
                        work.push(new_frame(self.text, percent_key));
                        continue 'frames;
                    };
                    top.partial = top.partial || percent.partial;
                    let digits = b"0123456789ABCDEF";
                    let high = digits[(top.key.byte >> 4) as usize];
                    let low = digits[(top.key.byte & 15) as usize];
                    while state.pair < 4 {
                        if state.percent_index == percent.len() {
                            state.pair += 1;
                            state.percent_index = 0;
                            state.high_index = 0;
                            continue;
                        }
                        let hi = if state.pair & 1 == 0 {
                            high
                        } else {
                            high.to_ascii_lowercase()
                        };
                        let lo = if state.pair & 2 == 0 {
                            low
                        } else {
                            low.to_ascii_lowercase()
                        };
                        let high_key = Key {
                            at: percent.at(state.percent_index),
                            byte: hi,
                        };
                        let Some(high_result) = self.memo.get(&high_key) else {
                            work.push(top);
                            work.push(new_frame(self.text, high_key));
                            continue 'frames;
                        };
                        top.partial = top.partial || high_result.partial;
                        if state.high_index == high_result.len() {
                            state.percent_index += 1;
                            state.high_index = 0;
                            continue;
                        }
                        let low_key = Key {
                            at: high_result.at(state.high_index),
                            byte: lo,
                        };
                        let Some(low_result) = self.memo.get(&low_key) else {
                            work.push(top);
                            work.push(new_frame(self.text, low_key));
                            continue 'frames;
                        };
                        top.partial = top.partial || low_result.partial;
                        for index in 0..low_result.len() {
                            add(&mut top.ends, low_result.at(index));
                        }
                        state.high_index += 1;
                    }
                    top.state = State::Finished;
                    work.push(top);
                }
                State::Finished => {
                    let rest = std::mem::take(&mut top.ends.rest);
                    let result = Result {
                        first: top.ends.first,
                        rest,
                        partial: top.partial,
                    };
                    self.memo.insert(top.key, result);
                }
            }
        }
        self.memo.get(&wanted).cloned().expect("decoded")
    }
}

/// A frame for one key.
///
/// Upstream: `credential.zig:231  fn newFrame`.
fn new_frame(text: &[u8], key: Key) -> Frame {
    let mut frame = Frame {
        key,
        ends: Ends::default(),
        partial: key.at == text.len(),
        state: State::Finished,
    };
    if key.at < text.len() && text[key.at] == key.byte {
        frame.ends.first = Some(key.at + 1);
    }
    if key.byte == b'%' {
        frame.state = State::Percent(Percent::default());
    } else if key.at < text.len() && text[key.at] == b'%' {
        frame.state = State::Encoded(Encoded::default());
    }
    frame
}

/// Adds an endpoint once.
///
/// Upstream: `credential.zig:243  fn add`.
fn add(ends: &mut Ends, end: usize) {
    if ends.first.is_none() {
        ends.first = Some(end);
        return;
    }
    if ends.first == Some(end) {
        return;
    }
    if ends.rest.contains(&end) {
        return;
    }
    ends.rest.push(end);
}

/// Adds an endpoint once to a plain list.
///
/// Upstream: `credential.zig:254  fn appendUnique`.
fn append_unique(ends: &mut Vec<usize>, end: usize) {
    if ends.contains(&end) {
        return;
    }
    ends.push(end);
}

/// A possible first matcher byte; percent can begin any literal or nested
/// encoding.
///
/// Upstream: `credential.zig:261  fn prefixStart`.
fn prefix_start(text: &[u8], secrets: &[&[u8]]) -> bool {
    if text.is_empty() {
        return false;
    }
    if text[0] == b'%' {
        return !secrets.is_empty();
    }
    secrets
        .iter()
        .any(|secret| !secret.is_empty() && secret[0] == text[0])
}

/// The count of original bytes forming a decoded credential prefix of at
/// least [`MIN_PREFIX`] bytes before a disambiguating suffix.
///
/// Upstream: `credential.zig:266  pub fn sensitivePrefix`.
pub fn sensitive_prefix(text: &[u8], secrets: &[&[u8]]) -> usize {
    if !prefix_start(text, secrets) {
        return 0;
    }
    let mut sensitive: usize = 0;
    // Hold and prefix length belong to one secret; combining them across
    // secrets can consume a safe suffix.
    for secret in secrets {
        if secret.is_empty() {
            continue;
        }
        let mut own: usize = 0;
        for end in 1..text.len() + 1 {
            let mut matcher = Matcher::new(&text[..end]);
            let found = matcher.match_secret(0, secret);
            if found.hold {
                if found.prefix_len >= MIN_PREFIX {
                    own = own.max(end);
                }
                continue;
            }
            if found.prefix_len >= MIN_PREFIX {
                own = end - 1;
                break;
            }
            // A disproved escape below the real decoded prefix minimum is
            // safe.
            own = 0;
            break;
        }
        sensitive = sensitive.max(own);
    }
    sensitive
}

/// Whether any complete credential or decoded prefix of at least
/// [`MIN_PREFIX`] bytes occurs at any encoding depth.
///
/// Upstream: `credential.zig:290  pub fn contains`.
pub fn contains(text: &[u8], secrets: &[&[u8]]) -> bool {
    let mut matcher = Matcher::new(text);
    let mut i = 0;
    while i < text.len() {
        if matcher.secret_at(i, secrets).consumed > 0 {
            return true;
        }
        if sensitive_prefix(&text[i..], secrets) > 0 {
            return true;
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `credential.zig:301  test "credential matcher: 1024 nested
    /// encodings use bounded call depth"`.
    #[test]
    fn nested_encodings_use_bounded_call_depth() {
        let mut encoded = b"a/b".to_vec();
        for _ in 0..1024 {
            let mut next = Vec::new();
            for &byte in &encoded {
                if byte == b'%' {
                    next.extend_from_slice(b"%25");
                } else {
                    next.push(byte);
                }
            }
            encoded = next;
        }
        let mut matcher = Matcher::new(&encoded);
        let span = matcher.span_from(0, b"a/b").expect("a span");
        assert_eq!(span.start, 0);
        assert_eq!(span.end, encoded.len());
    }

    /// Upstream has no walk for the helpers; this one pins literal and
    /// nested percent forms, the span and the sensitive prefix.
    #[test]
    fn literal_and_percent_forms_match() {
        let span = Matcher::new(b"x a/b y")
            .span_from(0, b"a/b")
            .expect("a span");
        assert_eq!(span, Span { start: 2, end: 5 });
        assert!(contains(b"x a/b y", &[b"a/b"]));
        assert!(!contains(b"x a/b y", &[b"c/d"]));
        assert!(contains(b"a%2Fb", &[b"a/b"]));
        assert!(contains(b"a%252Fb", &[b"a/b"]));
        assert!(!contains(b"a%2Fb", &[b"a/bc"]));
        assert_eq!(sensitive_prefix(b"abcd", &[b"abcdef"]), 4);
        assert_eq!(sensitive_prefix(b"zzz", &[b"a/b"]), 0);
        assert_eq!(WITHHELD, "[withheld]");
    }
}
