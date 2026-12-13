//! Code point helpers with Python str semantics: indexing, whitespace, case
//! mapping and printability.
//!
//! Port of `zig/src/core/template/unicode.zig` (203 lines).

use super::unicode_data as data;

/// Decodes the code point at `i` and advances past it; bytes are valid UTF-8
/// from JSON or the template.
///
/// Upstream: `unicode.zig:7  pub fn next`.
pub fn next(s: &[u8], i: &mut usize) -> u32 {
    let start = *i;
    let n = match s.get(start) {
        Some(&b) => utf8_len(b),
        None => 1,
    };
    let end = (start + n).min(s.len());
    *i = end;
    std::str::from_utf8(&s[start..end])
        .ok()
        .and_then(|t| t.chars().next())
        .map_or(u32::from(s[start]), |c| c as u32)
}

fn utf8_len(b: u8) -> usize {
    match b {
        0..=0x7f => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        // A continuation or invalid lead byte: upstream's length error is 1.
        _ => 1,
    }
}

/// The code point count.
///
/// Upstream: `unicode.zig:14  pub fn count`.
pub fn count(s: &[u8]) -> usize {
    s.iter().filter(|&&c| c & 0xC0 != 0x80).count()
}

/// Byte offset of code point `cp_index`, clamped to the end.
///
/// Upstream: `unicode.zig:21  pub fn offset`.
pub fn offset(s: &[u8], cp_index: usize) -> usize {
    let mut i: usize = 0;
    let mut k: usize = 0;
    while i < s.len() && k < cp_index {
        _ = next(s, &mut i);
        k += 1;
    }
    i
}

/// Python's whitespace.
///
/// Upstream: `unicode.zig:28  pub fn isSpace`.
pub fn is_space(cp: u32) -> bool {
    matches!(
        cp,
        0x09..=0x0D
            | 0x1C..=0x20
            | 0x85
            | 0xA0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
    )
}

/// Whether `cp` falls in one of a table's sorted inclusive `[first, last]`
/// pairs.
fn in_table(t: &[u32], cp: u32) -> bool {
    let mut lo: usize = 0;
    let mut hi: usize = t.len() / 2;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if cp < t[2 * mid] {
            hi = mid;
        } else if cp > t[2 * mid + 1] {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}

/// Python's `str.isprintable`.
///
/// Upstream: `unicode.zig:46  pub fn isPrintable`.
pub fn is_printable(cp: u32) -> bool {
    !in_table(data::NONPRINTABLE, cp)
}

/// CPython's Final_Sigma context for the capital sigma at bytes `[at, end)`
/// of the original string.
fn final_sigma(s: &[u8], at: usize, end: usize) -> bool {
    let mut j = at;
    let before: u32 = loop {
        if j == 0 {
            return false;
        }
        let mut b = j - 1;
        while b > 0 && s[b] & 0xC0 == 0x80 {
            b -= 1;
        }
        let mut k = b;
        let c = next(s, &mut k);
        j = b;
        if !in_table(data::CASE_IGNORABLE, c) {
            break c;
        }
    };
    if !in_table(data::CASED, before) {
        return false;
    }
    let mut k = end;
    while k < s.len() {
        let c = next(s, &mut k);
        if !in_table(data::CASE_IGNORABLE, c) {
            return !in_table(data::CASED, c);
        }
    }
    true
}

/// Appends `cp` as UTF-8, or the replacement character when it is no scalar.
///
/// Upstream: `unicode.zig:70  pub fn encode`.
pub fn encode(out: &mut Vec<u8>, cp: u32) {
    match char::from_u32(cp) {
        Some(c) => {
            let mut buf = [0u8; 4];
            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
        }
        None => out.extend_from_slice("\u{FFFD}".as_bytes()),
    }
}

fn mapped(runs: &[[i32; 4]], special: &[[u32; 4]], cp: u32, out: &mut [u32; 3]) -> usize {
    for row in special {
        if row[0] == cp {
            let mut n: usize = 0;
            while n < 3 && row[n + 1] != 0 {
                out[n] = row[n + 1];
                n += 1;
            }
            return n;
        }
    }
    let mut lo: usize = 0;
    let mut hi: usize = runs.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let r = runs[mid];
        if (cp as i32) < r[0] {
            hi = mid;
        } else if (cp as i32) > r[1] {
            lo = mid + 1;
        } else {
            out[0] = if (cp as i32 - r[0]).rem_euclid(r[3]) == 0 {
                (cp as i32 + r[2]) as u32
            } else {
                cp
            };
            return 1;
        }
    }
    out[0] = cp;
    1
}

/// Python `str.lower()`, including the Final_Sigma rule for capital sigma.
///
/// Upstream: `unicode.zig:99  pub fn lower`.
pub fn lower(s: &[u8]) -> Vec<u8> {
    convert(s, data::LOWER, data::LOWER_SPECIAL, true)
}

/// Python `str.upper()`.
///
/// Upstream: `unicode.zig:103  pub fn upper`.
pub fn upper(s: &[u8]) -> Vec<u8> {
    convert(s, data::UPPER, data::UPPER_SPECIAL, false)
}

/// Python `str.capitalize()`: the first code point in titlecase, the rest as
/// `lower()` leaves them (Final_Sigma included).
///
/// Upstream: `unicode.zig:108  pub fn capitalize`.
pub fn capitalize(s: &[u8]) -> Vec<u8> {
    if s.is_empty() {
        return Vec::new();
    }
    let mut i = 0;
    let cp = next(s, &mut i);
    let low = lower(s);
    // Lower(s) starts with it: Final_Sigma needs a cased letter before.
    let first = lower(&s[..i]);
    let mut out = Vec::new();
    let mut buf = [0u32; 3];
    let n = title(cp, &mut buf);
    for &m in &buf[..n] {
        encode(&mut out, m);
    }
    out.extend_from_slice(&low[first.len()..]);
    out
}

/// SpecialCasing's titlecase mappings that differ from the uppercase ones.
const TITLE_SPECIAL: [[u32; 4]; 23] = [
    [0x00DF, 'S' as u32, 's' as u32, 0],
    [0xFB00, 'F' as u32, 'f' as u32, 0],
    [0xFB01, 'F' as u32, 'i' as u32, 0],
    [0xFB02, 'F' as u32, 'l' as u32, 0],
    [0xFB03, 'F' as u32, 'f' as u32, 'i' as u32],
    [0xFB04, 'F' as u32, 'f' as u32, 'l' as u32],
    [0xFB05, 'S' as u32, 't' as u32, 0],
    [0xFB06, 'S' as u32, 't' as u32, 0],
    [0x0587, 0x0535, 0x0582, 0],
    [0xFB13, 0x0544, 0x0576, 0],
    [0xFB14, 0x0544, 0x0565, 0],
    [0xFB15, 0x0544, 0x056B, 0],
    [0xFB16, 0x054E, 0x0576, 0],
    [0xFB17, 0x0544, 0x056D, 0],
    [0x1FB2, 0x1FBA, 0x0345, 0],
    [0x1FB4, 0x0386, 0x0345, 0],
    [0x1FC2, 0x1FCA, 0x0345, 0],
    [0x1FC4, 0x0389, 0x0345, 0],
    [0x1FF2, 0x1FFA, 0x0345, 0],
    [0x1FF4, 0x038F, 0x0345, 0],
    [0x1FB7, 0x0391, 0x0342, 0x0345],
    [0x1FC7, 0x0397, 0x0342, 0x0345],
    [0x1FF7, 0x03A9, 0x0342, 0x0345],
];

/// A code point's titlecase: UnicodeData's and SpecialCasing's where they
/// differ from uppercase, else the uppercase.
fn title(cp: u32, out: &mut [u32; 3]) -> usize {
    for row in TITLE_SPECIAL {
        if row[0] == cp {
            let mut n: usize = 0;
            while n < 3 && row[n + 1] != 0 {
                out[n] = row[n + 1];
                n += 1;
            }
            return n;
        }
    }
    out[0] = match cp {
        0x01C4..=0x01C6 => 0x01C5,
        0x01C7..=0x01C9 => 0x01C8,
        0x01CA..=0x01CC => 0x01CB,
        0x01F1..=0x01F3 => 0x01F2,
        0x1F80..=0x1F87 | 0x1F90..=0x1F97 | 0x1FA0..=0x1FA7 => cp + 8,
        0x1FB3 | 0x1FC3 | 0x1FF3 => cp + 9,
        0x10D0..=0x10FA
        | 0x10FD..=0x10FF
        | 0x1F88..=0x1F8F
        | 0x1F98..=0x1F9F
        | 0x1FA8..=0x1FAF
        | 0x1FBC
        | 0x1FCC
        | 0x1FFC => cp,
        _ => return mapped(data::UPPER, data::UPPER_SPECIAL, cp, out),
    };
    1
}

fn convert(s: &[u8], runs: &[[i32; 4]], special: &[[u32; 4]], to_lower: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    let mut i: usize = 0;
    while i < s.len() {
        if s[i] < 0x80 {
            out.push(if to_lower {
                s[i].to_ascii_lowercase()
            } else {
                s[i].to_ascii_uppercase()
            });
            i += 1;
            continue;
        }
        let at = i;
        let cp = next(s, &mut i);
        if to_lower && cp == 0x3A3 {
            encode(&mut out, if final_sigma(s, at, i) { 0x3C2 } else { 0x3C3 });
            continue;
        }
        let mut buf = [0u32; 3];
        let n = mapped(runs, special, cp, &mut buf);
        for &m in &buf[..n] {
            encode(&mut out, m);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors unicode.zig:177: capitalize as Python's `str.capitalize`.
    #[test]
    fn capitalize_as_pythons_str_capitalize() {
        let pairs: [(&str, &str); 10] = [
            ("high", "High"),
            ("hELLO wORLD", "Hello world"),
            ("", ""),
            ("\u{1C6}emal", "\u{1C5}emal"),
            ("\u{DF}x", "Ssx"),
            ("\u{FB01}N", "Fin"),
            ("\u{391}\u{3A3}", "\u{391}\u{3C2}"),
            ("\u{10D0}\u{10D1}", "\u{10D0}\u{10D1}"),
            ("\u{1F80}A", "\u{1F88}a"),
            ("\u{1FB7}", "\u{391}\u{342}\u{345}"),
        ];
        for (input, want) in pairs {
            let got = capitalize(input.as_bytes());
            assert_eq!(got, want.as_bytes(), "{input:?}");
        }
    }

    /// Mirrors unicode.zig:186: python whitespace, printability and case
    /// tables.
    #[test]
    fn python_whitespace_printability_and_case_tables() {
        assert!(is_space(0x3000) && is_space(0x1C) && !is_space(0x200B));
        assert!(
            is_printable('a' as u32)
                && is_printable(0x1F44B)
                && !is_printable(0xA0)
                && !is_printable(0x200D)
                && !is_printable(0x7F)
        );
        assert_eq!(upper("straße ǆ ﬁ".as_bytes()), "STRASSE Ǆ FI".as_bytes());
        assert_eq!(lower("ÆØÅ İ ǅ".as_bytes()), "æøå i\u{307} ǆ".as_bytes());
        let pairs: [(&str, &str); 7] = [
            ("ΟΔΥΣΣΕΥΣ", "οδυσσευς"),
            ("Σ", "σ"),
            ("AΣ", "aς"),
            ("AΣB", "aσb"),
            ("A'Σ", "a'ς"),
            ("AΣ'", "aς'"),
            ("AΣ'b", "aσ'b"),
        ];
        for (input, want) in pairs {
            let got = lower(input.as_bytes());
            assert_eq!(got, want.as_bytes(), "{input:?}");
        }
        assert_eq!(count("a世👋".as_bytes()), 3);
        assert_eq!(offset("a世👋".as_bytes(), 2), 4);
    }
}
