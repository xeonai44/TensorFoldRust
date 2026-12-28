//! Extensible streaming pre-tokenizer scanners; currently implements
//! o200k / Inkling-2 Split bit-identically.
//!
//! Port of `zig/src/core/tokenizer/fast_split.zig` (307 lines) and its regex
//! parity/fuzz test.

use super::unicode;

/// Supported fast pre-tokenizer regex families (`fast_split.zig:7  pub const Kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    O200k,
}

/// The exact Split regex used by Inkling 2 Mini and o200k checkpoints
/// (`fast_split.zig:10  pub const o200k_pattern`).
pub const O200K_PATTERN: &str = concat!(
    r#"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#,
    r#"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#,
    r#"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
);

/// Returns the matching fast scanner kind if `pattern` has an exact verified
/// fast implementation (`fast_split.zig:16  pub fn detect`).
#[must_use]
pub fn detect(pattern: &str) -> Option<Kind> {
    if pattern == O200K_PATTERN {
        Some(Kind::O200k)
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct Flags {
    letter: bool,
    number: bool,
    space: bool,
    /// Lu, Lt, Lm, Lo, M
    head: bool,
    /// Ll, Lm, Lo, M
    tail: bool,
    /// \r or \n
    newline: bool,
}

impl Flags {
    const NONE: Flags = Flags {
        letter: false,
        number: false,
        space: false,
        head: false,
        tail: false,
        newline: false,
    };
}

const fn ascii_flags(b: u8) -> Flags {
    let is_upper = b >= b'A' && b <= b'Z';
    let is_lower = b >= b'a' && b <= b'z';
    let is_num = b >= b'0' && b <= b'9';
    let is_sp = (b >= 9 && b <= 13) || b == b' ';
    Flags {
        letter: is_upper || is_lower,
        number: is_num,
        space: is_sp,
        head: is_upper,
        tail: is_lower,
        newline: b == b'\r' || b == b'\n',
    }
}

const ASCII_TABLE: [Flags; 128] = {
    let mut tbl = [Flags::NONE; 128];
    let mut b = 0usize;
    while b < 128 {
        tbl[b] = ascii_flags(b as u8);
        b += 1;
    }
    tbl
};

struct CharInfo {
    len: usize,
    cp: u32,
    f: Flags,
}

fn classify(s: &[u8], i: usize) -> CharInfo {
    let b = s[i];
    if b < 0x80 {
        return CharInfo {
            len: 1,
            cp: u32::from(b),
            f: ASCII_TABLE[b as usize],
        };
    }
    let d = unicode::decode_at(s, i);
    let cat = unicode::category(d.cp);
    let m = unicode::bit(cat);
    CharInfo {
        len: d.len,
        cp: d.cp,
        f: Flags {
            letter: (m & unicode::LETTER) != 0,
            number: (m & unicode::NUMBER) != 0,
            space: unicode::is_space(d.cp),
            head: (m
                & (unicode::bit(unicode::Category::Lu)
                    | unicode::bit(unicode::Category::Lt)
                    | unicode::bit(unicode::Category::Lm)
                    | unicode::bit(unicode::Category::Lo)
                    | unicode::MARK))
                != 0,
            tail: (m
                & (unicode::bit(unicode::Category::Ll)
                    | unicode::bit(unicode::Category::Lm)
                    | unicode::bit(unicode::Category::Lo)
                    | unicode::MARK))
                != 0,
            newline: false,
        },
    }
}

fn is_s(cp: u32) -> bool {
    cp == u32::from(b's') || cp == u32::from(b'S') || cp == 0x017F
}

fn ascii_eq_lower(b: u8, lower: u8) -> bool {
    b == lower || b == lower - (b'a' - b'A')
}

/// Case-insensitive `(?i:'s|'t|'re|'ve|'m|'ll|'d)?` matching regex.zig
/// (`fast_split.zig:76  fn matchContraction`).
fn match_contraction(s: &[u8], at: usize) -> usize {
    if at + 1 >= s.len() || s[at] != b'\'' {
        return 0;
    }
    let d = unicode::decode_at(s, at + 1);
    if is_s(d.cp) {
        return 1 + d.len;
    }
    let b = s[at + 1];
    if b >= 0x80 {
        return 0;
    }
    if ascii_eq_lower(b, b't') || ascii_eq_lower(b, b'm') || ascii_eq_lower(b, b'd') {
        return 2;
    }
    if at + 2 >= s.len() {
        return 0;
    }
    let c = s[at + 2];
    if (ascii_eq_lower(b, b'r') && ascii_eq_lower(c, b'e'))
        || (ascii_eq_lower(b, b'v') && ascii_eq_lower(c, b'e'))
        || (ascii_eq_lower(b, b'l') && ascii_eq_lower(c, b'l'))
    {
        return 3;
    }
    0
}

/// Branch 1 (`fast_split.zig:91  fn tryBranch1At`).
fn try_branch1_at(s: &[u8], p1: usize) -> Option<usize> {
    let mut i = p1;
    let mut last_tail: Option<usize> = None;
    while i < s.len() {
        let ch = classify(s, i);
        if !ch.f.head {
            break;
        }
        if ch.f.tail {
            last_tail = Some(i);
        }
        i += ch.len;
    }
    let end = if i < s.len() && classify(s, i).f.tail {
        let mut end = i;
        while end < s.len() {
            let ch = classify(s, end);
            if !ch.f.tail {
                break;
            }
            end += ch.len;
        }
        end
    } else {
        // Backtrack greedy head-class across Lu/Lt chars so `+` captures the
        // last shared Lm/Lo/M char.
        let lt = last_tail?;
        lt + unicode::decode_at(s, lt).len
    };
    Some(end + match_contraction(s, end))
}

/// Branch 2 (`fast_split.zig:111  fn tryBranch2At`).
fn try_branch2_at(s: &[u8], p1: usize) -> Option<usize> {
    let mut i = p1;
    let mut count = 0usize;
    while i < s.len() {
        let ch = classify(s, i);
        if !ch.f.head {
            break;
        }
        i += ch.len;
        count += 1;
    }
    if count == 0 {
        return None;
    }
    while i < s.len() {
        let ch = classify(s, i);
        if !ch.f.tail {
            break;
        }
        i += ch.len;
    }
    Some(i + match_contraction(s, i))
}

/// Optional prefix `[^\r\n\p{L}\p{N}]?` (greedy: try consuming first, then
/// empty) (`fast_split.zig:127  fn tryWord`).
#[allow(clippy::question_mark, reason = "optional prefix mirrors upstream tryWord")]
fn try_word(
    s: &[u8],
    pos: usize,
    try_at: fn(&[u8], usize) -> Option<usize>,
) -> Option<usize> {
    let ch = classify(s, pos);
    let can_prefix = !ch.f.newline && !ch.f.letter && !ch.f.number;
    if can_prefix
        && let Some(end) = try_at(s, pos + ch.len)
    {
        return Some(end);
    }
    try_at(s, pos)
}

/// Next match span `[start, end]` starting at `pos.*` for `kind`, advancing
/// `pos.*` to `end`; null at EOF (`fast_split.zig:135  pub fn next`).
pub fn next(kind: Kind, s: &[u8], pos: &mut usize) -> Option<[usize; 2]> {
    match kind {
        Kind::O200k => next_o200k(s, pos),
    }
}

fn next_o200k(s: &[u8], pos: &mut usize) -> Option<[usize; 2]> {
    let start = *pos;
    if start >= s.len() {
        return None;
    }
    let ch0 = classify(s, start);

    // Branches 1 and 2: letters/marks with optional non-letter/number/newline
    // prefix and contraction.
    if let Some(end) = try_word(s, start, try_branch1_at) {
        *pos = end;
        return Some([start, end]);
    }
    if let Some(end) = try_word(s, start, try_branch2_at) {
        *pos = end;
        return Some([start, end]);
    }

    // Branch 3: `\p{N}{1,3}`.
    if ch0.f.number {
        let mut end = start + ch0.len;
        let mut n = 1usize;
        while n < 3 && end < s.len() {
            let ch = classify(s, end);
            if !ch.f.number {
                break;
            }
            end += ch.len;
            n += 1;
        }
        *pos = end;
        return Some([start, end]);
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`.
    let p4_start = if ch0.cp == u32::from(b' ') {
        start + 1
    } else {
        start
    };
    if p4_start < s.len() {
        let c4 = classify(s, p4_start);
        if !c4.f.space && !c4.f.letter && !c4.f.number {
            let mut end = p4_start + c4.len;
            while end < s.len() {
                let ch = classify(s, end);
                if ch.f.space || ch.f.letter || ch.f.number {
                    break;
                }
                end += ch.len;
            }
            while end < s.len() && (s[end] == b'\r' || s[end] == b'\n' || s[end] == b'/') {
                end += 1;
            }
            *pos = end;
            return Some([start, end]);
        }
    }

    // Branches 5, 6, 7: `\s*[\r\n]+ | \s+(?!\S) | \s+`.
    if ch0.f.space {
        let mut end = start + ch0.len;
        let mut last_rn_end: Option<usize> = if ch0.f.newline { Some(end) } else { None };
        let mut prev_start = start;
        while end < s.len() {
            let ch = classify(s, end);
            if !ch.f.space {
                break;
            }
            prev_start = end;
            end += ch.len;
            if ch.f.newline {
                last_rn_end = Some(end);
            }
        }
        if let Some(rn) = last_rn_end {
            *pos = rn;
            return Some([start, rn]);
        }
        let split_end = if end < s.len() && prev_start > start {
            prev_start
        } else {
            end
        };
        *pos = split_end;
        return Some([start, split_end]);
    }

    // Every valid UTF-8 codepoint belongs to \p{L}, \p{N}, \s, or
    // [^\s\p{L}\p{N}].
    *pos = start + ch0.len;
    Some([start, start + ch0.len])
}

/// Finds a safe parallel-chunk split `i` in `[min_pos, max_pos]` for `kind`,
/// else null (`fast_split.zig:244  pub fn findSafeCut`).
#[must_use]
pub fn find_safe_cut(
    kind: Kind,
    s: &[u8],
    target: usize,
    min_pos: usize,
    max_pos: usize,
) -> Option<usize> {
    match kind {
        Kind::O200k => find_safe_cut_o200k(s, target, min_pos, max_pos),
    }
}

fn find_safe_cut_o200k(
    s: &[u8],
    target: usize,
    min_pos: usize,
    max_pos: usize,
) -> Option<usize> {
    let lo = min_pos.max(1);
    let hi = max_pos.min(s.len().saturating_sub(1));
    if lo > hi {
        return None;
    }
    let t = target.clamp(lo, hi);
    let mut delta = 0usize;
    while t + delta <= hi || (t >= lo + delta && delta > 0) {
        if t + delta <= hi {
            let p = t + delta;
            if s[p - 1] == b'\n' && is_ascii_alnum(s[p]) {
                return Some(p);
            }
        }
        if delta > 0 && t >= lo + delta {
            let p = t - delta;
            if s[p - 1] == b'\n' && is_ascii_alnum(s[p]) {
                return Some(p);
            }
        }
        delta += 1;
    }
    None
}

fn is_ascii_alnum(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::regex::{Matcher, Regex};

    const FIXED: &[&str] = &[
        "",
        "hello world",
        "   foo   bar  ",
        "  \r\n  \n  baz",
        "foo's bar'T baz'RE qux've I'm we'll He'd it'\u{017F} ",
        "AbCDeF1234567!@#   ///\r\n\n\t ",
        "cafe\u{0301} あいうA \u{0301}b \u{0301} A\u{3042}B \u{0661}\u{0662}\u{0663}\u{0664}",
        " ! ? \r\n/// !a !A !1 ! ",
        "\"Hello\" (world) [1234] \t\n\n  \n ",
    ];

    const POOL: &[&str] = &[
        "a", "A", "z", "Z", "0", "9", " ", "\t", "\r", "\n", "/", "'", "s", "S", "t", "r",
        "e", "v", "m", "l", "d", "!", ".", ",", "\"", "(", ")", "é", "e\u{0301}",
        "\u{0301}", "あ", "漢", "\u{017F}", "\u{00A0}", "🚀", "\u{0661}",
    ];

    fn check_parity(re: &Regex, s: &str) {
        let mut m = Matcher::default();
        let mut expected = Vec::new();
        re.find_all(&mut m, s.as_bytes(), &mut expected).unwrap();
        let mut got = Vec::new();
        let mut pos = 0usize;
        while let Some(span) = next(Kind::O200k, s.as_bytes(), &mut pos) {
            got.push(span);
        }
        assert_eq!(expected, got, "text {s:?}");
    }

    /// Mirrors `fast_split.zig:279` test "fast_split matches regex.zig across
    /// edge cases and 20k fuzzed strings".
    #[test]
    fn fast_split_matches_regex_across_edges_and_fuzzed_strings() {
        let re = Regex::compile(O200K_PATTERN).unwrap();
        for s in FIXED {
            check_parity(&re, s);
        }
        let mut state: u64 = 0x5eed_1234;
        let mut rnd = |bound: usize| -> usize {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        for _ in 0..20_000 {
            let mut buf = String::new();
            let pieces = rnd(18);
            for _ in 0..pieces {
                buf.push_str(POOL[rnd(POOL.len())]);
            }
            check_parity(&re, &buf);
        }
    }

    /// Port-added: pattern detection and safe parallel cut scans around a
    /// newline followed by an ASCII alnum.
    #[test]
    fn detect_and_safe_cuts() {
        assert_eq!(Some(Kind::O200k), detect(O200K_PATTERN));
        assert_eq!(None, detect("split"));
        // no earlier safe cut: scans right to the \n before "world" (index 7)
        assert_eq!(Some(7), find_safe_cut(Kind::O200k, b"abcdef\nworld", 3, 1, 10));
        // scans left when the nearest safe cut is behind the target
        assert_eq!(Some(3), find_safe_cut(Kind::O200k, b"ab\ncd", 4, 1, 4));
        // equal distance prefers the right candidate first
        assert_eq!(Some(6), find_safe_cut(Kind::O200k, b"hello\nworld\nnext", 8, 1, 15));
        assert_eq!(None, find_safe_cut(Kind::O200k, b"abcdef", 3, 1, 5));
        assert_eq!(None, find_safe_cut(Kind::O200k, b"a", 0, 0, 0));
    }
}
