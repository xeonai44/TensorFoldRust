//! Text as the lesson's checks compare it: words where a script uses
//! spaces, character pairs where it does not.
//!
//! Port of `zig/src/server/slide_units.zig` (179 lines). The upstream
//! `Unit.word` borrows the iterator's own 48-byte buffer (a word lasts
//! until the next unit); the port's units own their normalised words.

/// The bytes of a sentence's end at `i`: ASCII . ! ? before a space or
/// the end, or 。！？ wherever they stand; else 0 (upstream slide_units
/// .zig:5 sentenceEnd).
pub fn sentence_end(t: &[u8], i: usize) -> usize {
    let ch = t[i];
    if matches!(ch, b'.' | b'!' | b'?') {
        return usize::from(i + 1 == t.len() || t[i + 1].is_ascii_whitespace());
    }
    if ch < 0x80 {
        return 0;
    }
    let len = utf8_len(ch);
    if i + len > t.len() {
        return 0;
    }
    match decode(&t[i..i + len]) {
        Some(c) if full_stop(c) => len,
        _ => 0,
    }
}

/// Whether text ends as a finished sentence: . ! ? or 。！？ (upstream
/// slide_units.zig:15 endsSentence).
pub fn ends_sentence(t: &[u8]) -> bool {
    if t.is_empty() {
        return false;
    }
    if b".!?".contains(&t[t.len() - 1]) {
        return true;
    }
    let mut start = t.len() - 1;
    while start > 0 && t[start] & 0xC0 == 0x80 {
        start -= 1;
    }
    decode(&t[start..]).is_some_and(full_stop)
}

/// 。！？ and their half- and full-width kin: a sentence ends there,
/// with or without a space after (upstream slide_units.zig:25
/// fullStop).
pub fn full_stop(c: u32) -> bool {
    c == 0x3002 || c == 0xFF01 || c == 0xFF1F || c == 0xFF0E || c == 0xFF61
}

/// Content words a fact's teller would not say by chance, compared
/// without case or British spellings (upstream slide_units.zig:30
/// common).
const COMMON: [&str; 29] = [
    "that", "this", "with", "from", "have", "been", "were", "they", "them", "their", "there",
    "what", "when", "which", "where", "about", "would", "could", "should", "called", "named",
    "also", "just", "very", "into", "your", "mine", "ours", "will",
];

/// A word worth comparing: four letters or more, or any with a digit,
/// and not a common one (upstream slide_units.zig:39 notable_).
pub fn notable_word(word: &str) -> bool {
    if word.len() < 4 && !word.bytes().any(|b| b.is_ascii_digit()) {
        return false;
    }
    !is_common(word)
}

/// A word worth comparing in a sentence: a notable one, or a short name
/// (capitalised, three letters, not the first) (upstream slide_units.zig
/// :44 marked_).
pub fn marked_word(raw: &str, word: &str, first: bool) -> bool {
    notable_word(word)
        || (word.len() == 3
            && !first
            && raw.as_bytes().first().is_some_and(u8::is_ascii_uppercase)
            && !is_common(word))
}

/// (upstream slide_units.zig:55 delimiters)
pub const DELIMITERS: &[u8] = b" \t\r\n,;:!?()[]\"*-";

/// Whether `text` holds `word` (a unit, already normal) as a unit of its
/// own (upstream slide_units.zig:57 says).
pub fn says(text: &str, word: &str) -> bool {
    Units::new(text).any(|u| u.word == word)
}

/// One unit a text compares by: a word, or a pair of neighbouring
/// characters in a script written without spaces (upstream slide_units
/// .zig:64 Unit).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    /// as written
    pub raw: String,
    /// made normal
    pub word: String,
    /// the text's first unit
    pub first: bool,
    /// characters of a script without spaces
    pub paired: bool,
}

impl Unit {
    /// A notable word or short name, or a pair with a non-hiragana
    /// character (hiragana alone is mostly grammar) (upstream
    /// slide_units.zig:72 notable).
    pub fn notable(&self) -> bool {
        if !self.paired {
            return notable_word(&self.word);
        }
        self.word
            .chars()
            .any(|c| !(0x3040..=0x309F).contains(&(c as u32)))
    }

    /// (upstream slide_units.zig:80 marked)
    pub fn marked(&self) -> bool {
        if self.paired {
            self.notable()
        } else {
            marked_word(&self.raw, &self.word, self.first)
        }
    }
}

/// A text's units: words where a script uses spaces, neighbouring
/// character pairs where it doesn't (one alone stays) (upstream
/// slide_units.zig:88 Units).
pub struct Units<'a> {
    text: &'a str,
    bytes: &'a [u8],
    at: usize,
    /// the unit under construction spans a token's bytes
    token_end: usize,
    paired: bool,
    count: usize,
}

impl<'a> Units<'a> {
    pub fn new(text: &'a str) -> Units<'a> {
        Units {
            text,
            bytes: text.as_bytes(),
            at: 0,
            token_end: 0,
            paired: false,
            count: 0,
        }
    }

    /// (upstream slide_units.zig:97 next)
    #[allow(clippy::should_implement_trait)] // the Iterator impl delegates here
    pub fn next(&mut self) -> Option<Unit> {
        loop {
            if self.at >= self.token_end {
                // the next token: delimited by DELIMITERS
                let start = self.at;
                let bytes = &self.bytes[start..];
                let tok_len = bytes
                    .iter()
                    .position(|b| DELIMITERS.contains(b))
                    .unwrap_or(bytes.len());
                self.token_end = start + tok_len;
                self.at = start;
                if tok_len == 0 {
                    if start >= self.bytes.len() {
                        return None;
                    }
                    // a delimiter byte: step over it
                    self.at = start + 1;
                    self.token_end = self.at;
                    continue;
                }
                self.paired = false;
            }
            let (len, c) = self.char_at(self.at);
            if punctuation(c) {
                self.at += len;
                self.paired = false;
                continue;
            }
            if unspaced(c) {
                let after = self.at + len;
                let (next_len, d) = if after < self.token_end {
                    self.char_at(after)
                } else {
                    (0, 0xFFFD)
                };
                let start = self.at;
                self.at = after;
                if next_len > 0 && unspaced(d) {
                    self.paired = true;
                    let raw = &self.text[start..after + next_len];
                    return Some(self.emit(raw, raw, true));
                }
                let alone = !self.paired; // the end of a run was already the second half of a pair
                self.paired = false;
                if alone {
                    let raw = &self.text[start..after];
                    return Some(self.emit(raw, raw, true));
                }
                continue;
            }
            let start = self.at;
            while self.at < self.token_end {
                let (l, e) = self.char_at(self.at);
                if unspaced(e) || punctuation(e) {
                    break;
                }
                self.at += l;
            }
            self.paired = false;
            let raw = &self.text[start..self.at];
            return Some(self.emit(raw, &normal(raw), false));
        }
    }

    /// (upstream slide_units.zig:135 emit)
    fn emit(&mut self, raw: &str, word: &str, paired: bool) -> Unit {
        self.count += 1;
        Unit {
            raw: raw.to_string(),
            word: word.to_string(),
            first: self.count == 1,
            paired,
        }
    }

    /// The UTF-8 sequence's length and codepoint at `at` (upstream's
    /// utf8ByteLength/utf8Decode pair, 0xFFFD on bad sequences).
    fn char_at(&self, at: usize) -> (usize, u32) {
        let b = self.bytes[at];
        let len = utf8_len(b);
        if at + len > self.token_end.min(self.bytes.len()) {
            return (1, 0xFFFD);
        }
        (len, decode(&self.bytes[at..at + len]).unwrap_or(0xFFFD))
    }
}

/// A UTF-8 sequence's length from its lead byte (1 on invalid leads).
fn utf8_len(b: u8) -> usize {
    match b {
        0x00..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 1,
    }
}

/// The codepoint of a UTF-8 sequence (None on invalid sequences).
fn decode(bytes: &[u8]) -> Option<u32> {
    std::str::from_utf8(bytes)
        .ok()
        .and_then(|s| s.chars().next())
        .map(|c| c as u32)
}

impl Iterator for Units<'_> {
    type Item = Unit;

    fn next(&mut self) -> Option<Unit> {
        Units::next(self)
    }
}

/// A character of a script written without spaces between words: kana,
/// CJK ideographs, Thai, Lao, Myanmar, Khmer (upstream slide_units.zig
/// :155 unspaced).
pub fn unspaced(c: u32) -> bool {
    (0x3040..=0x30FF).contains(&c)
        || (0x31F0..=0x31FF).contains(&c)
        || (0x3400..=0x4DBF).contains(&c)
        || (0x4E00..=0x9FFF).contains(&c)
        || (0xF900..=0xFAFF).contains(&c)
        || (0xFF66..=0xFF9F).contains(&c)
        || (0x0E00..=0x0EFF).contains(&c)
        || (0x1000..=0x109F).contains(&c)
        || (0x1780..=0x17FF).contains(&c)
        || (0x20000..=0x2FA1F).contains(&c)
}

/// Ideographic and full-width punctuation (、。「」！？ and the like): it
/// parts units as a space does (upstream slide_units.zig:164
/// punctuation).
pub fn punctuation(c: u32) -> bool {
    (0x3000..=0x303F).contains(&c)
        || (0xFF01..=0xFF0F).contains(&c)
        || (0xFF1A..=0xFF20).contains(&c)
        || (0xFF3B..=0xFF40).contains(&c)
        || (0xFF5B..=0xFF65).contains(&c)
}

/// A word lowercased, without a trailing full stop or 's, with British
/// "our" as "or" (colour, favourite) (upstream slide_units.zig:173
/// normal).
pub fn normal(raw: &str) -> String {
    let trimmed = raw.trim_end_matches(['.', '\'']);
    let word = trimmed.strip_suffix("'s").unwrap_or(trimmed);
    let bytes = word.as_bytes();
    let mut out = String::with_capacity(word.len());
    let mut i = 0;
    while i < bytes.len() {
        // SAFETY of plain ASCII: the "our"→"or" rewrite (upstream's
        // std.ascii.toLower pair)
        #[allow(clippy::manual_pattern_char_comparison, clippy::manual_is_ascii_check)]
        let ch = bytes[i] | 0x20;
        // upstream: std.ascii.toLower(word[i+1]) == 'u' and toLower(word[i+2]) == 'r'
        if ch == b'o'
            && i + 2 < bytes.len()
            && (bytes[i + 1] | 0x20) == b'u'
            && (bytes[i + 2] | 0x20) == b'r'
            && i > 0
        {
            out.push('o');
            i += 1; // the loop's own step then skips the 'u' (upstream's i += 1; continue)
        } else {
            out.push(ch as char);
        }
        i += 1;
    }
    out
}

/// (upstream slide_units.zig:194 isCommon)
pub fn is_common(word: &str) -> bool {
    COMMON.contains(&word)
}

#[cfg(test)]
mod tests {
    use super::{normal, says, sentence_end, Unit, Units};

    /// Units: words made normal, pairs of characters in scripts without
    /// spaces, punctuation parting them (upstream slide_units.zig:200 —
    /// mirrored).
    #[test]
    fn units_normalise_pair_and_part() {
        let units: Vec<Unit> = Units::new("My favourite colour, 鱈ちり。私").collect();
        let want = ["my", "favorite", "color", "鱈ち", "ちり", "私"];
        for (got, want) in units.iter().zip(want.iter()) {
            assert_eq!(&got.word, want); // a word lasts until the next unit
        }
        assert_eq!(units.len(), want.len());
        assert!(says("鱈ちりです。", "ちり") && !says("鱈ちりです。", "鱈り"));
        assert_eq!(sentence_end("です。".as_bytes(), 6), 3);
        let _ = normal("");
    }
}
