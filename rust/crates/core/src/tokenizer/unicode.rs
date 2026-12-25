//! Unicode for the tokenizer regex: general categories, White_Space, ASCII
//! case folds and UTF-8 scanning.
//!
//! Port of the parts of `zig/src/core/tokenizer/unicode.zig` the regex
//! matcher reads (lines 5-97, 234-270): general category lookup, property
//! masks, ASCII folds and UTF-8 decode/scan.

use super::unicode_data as data;

/// Unicode general categories in the upstream order (unicode.zig:5).
///
/// Upstream: `unicode.zig:5  pub const Category`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Category {
    Cn,
    Lu,
    Ll,
    Lt,
    Lm,
    Lo,
    Mn,
    Mc,
    Me,
    Nd,
    Nl,
    No,
    Pc,
    Pd,
    Ps,
    Pe,
    Pi,
    Pf,
    Po,
    Sm,
    Sc,
    Sk,
    So,
    Zs,
    Zl,
    Zp,
    Cc,
    Cf,
    Cs,
    Co,
}

const ALL: [Category; 30] = [
    Category::Cn,
    Category::Lu,
    Category::Ll,
    Category::Lt,
    Category::Lm,
    Category::Lo,
    Category::Mn,
    Category::Mc,
    Category::Me,
    Category::Nd,
    Category::Nl,
    Category::No,
    Category::Pc,
    Category::Pd,
    Category::Ps,
    Category::Pe,
    Category::Pi,
    Category::Pf,
    Category::Po,
    Category::Sm,
    Category::Sc,
    Category::Sk,
    Category::So,
    Category::Zs,
    Category::Zl,
    Category::Zp,
    Category::Cc,
    Category::Cf,
    Category::Cs,
    Category::Co,
];

/// The category's bit in a general-category mask.
///
/// Upstream: `unicode.zig:11  pub fn bit`.
pub const fn bit(c: Category) -> u32 {
    1u32 << (c as u32)
}

const fn bits(names: &[Category]) -> u32 {
    let mut m = 0u32;
    let mut i = 0;
    while i < names.len() {
        m |= bit(names[i]);
        i += 1;
    }
    m
}

/// Upstream: `unicode.zig:21  pub const letter`.
pub const LETTER: u32 = bits(&[
    Category::Lu,
    Category::Ll,
    Category::Lt,
    Category::Lm,
    Category::Lo,
]);
/// Upstream: `unicode.zig:22  pub const mark`.
pub const MARK: u32 = bits(&[Category::Mn, Category::Mc, Category::Me]);
/// Upstream: `unicode.zig:23  pub const number`.
pub const NUMBER: u32 = bits(&[Category::Nd, Category::Nl, Category::No]);
/// Upstream: `unicode.zig:24  pub const punctuation`.
pub const PUNCTUATION: u32 = bits(&[
    Category::Pc,
    Category::Pd,
    Category::Ps,
    Category::Pe,
    Category::Pi,
    Category::Pf,
    Category::Po,
]);
/// Upstream: `unicode.zig:25  pub const symbol`.
pub const SYMBOL: u32 = bits(&[Category::Sm, Category::Sc, Category::Sk, Category::So]);
/// Upstream: `unicode.zig:26  pub const separator`.
pub const SEPARATOR: u32 = bits(&[Category::Zs, Category::Zl, Category::Zp]);
/// Upstream: `unicode.zig:27  pub const other`.
pub const OTHER: u32 = bits(&[
    Category::Cc,
    Category::Cf,
    Category::Cs,
    Category::Co,
    Category::Cn,
]);

/// General category mask for a property name as Oniguruma spells it (`\p{L}`,
/// `\p{Lu}`, `\p{LC}`); case-insensitive.
///
/// Upstream: `unicode.zig:30  pub fn propertyMask`.
pub fn property_mask(name: &str) -> Option<u32> {
    let bytes = name.as_bytes();
    if bytes.len() == 1 {
        return match bytes[0].to_ascii_uppercase() {
            b'L' => Some(LETTER),
            b'M' => Some(MARK),
            b'N' => Some(NUMBER),
            b'P' => Some(PUNCTUATION),
            b'S' => Some(SYMBOL),
            b'Z' => Some(SEPARATOR),
            b'C' => Some(OTHER),
            _ => None,
        };
    }
    if bytes.len() != 2 {
        return None;
    }
    if name.eq_ignore_ascii_case("LC") {
        return Some(bits(&[Category::Lu, Category::Ll, Category::Lt]));
    }
    for (i, &c) in ALL.iter().enumerate() {
        if name.eq_ignore_ascii_case(data::CATEGORIES[i]) {
            return Some(bit(c));
        }
    }
    None
}

/// The general category of `cp` (binary search over the run table).
///
/// Upstream: `unicode.zig:59  pub fn category`.
pub fn category(cp: u32) -> Category {
    let runs = &data::CATEGORY_RUNS;
    let mut lo: usize = 0;
    let mut hi: usize = runs.len();
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if (runs[mid] >> 5) <= cp {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    ALL[(runs[lo] & 31) as usize]
}

/// White_Space: Oniguruma's `\s` and Rust's `char::is_whitespace` agree on
/// this set.
///
/// Upstream: `unicode.zig:71  pub fn isSpace`.
pub fn is_space(cp: u32) -> bool {
    if cp < 0x80 {
        return (9..=13).contains(&cp) || cp == b' ' as u32;
    }
    cp == 0x85 || (bit(category(cp)) & SEPARATOR) != 0
}

/// Code points whose simple case folding equals that of an ASCII letter,
/// including it.
///
/// Upstream: `unicode.zig:77  pub fn asciiCaseVariants`.
pub fn ascii_case_variants(c: u8, out: &mut [u32; 4]) -> &[u32] {
    let lower = c.to_ascii_lowercase();
    out[0] = u32::from(lower);
    let mut n: usize = 1;
    if c.is_ascii_alphabetic() {
        out[1] = u32::from(c.to_ascii_uppercase());
        n = 2;
        for fold in data::ASCII_FOLDS {
            if fold[1] == u32::from(lower) {
                out[n] = fold[0];
                n += 1;
            }
        }
    }
    &out[..n]
}

/// Whether the ASCII pair can start a multi-character case folding
/// (Oniguruma matches "ss" to U+00DF).
///
/// Upstream: `unicode.zig:93  pub fn isMultiFoldPair`.
pub fn is_multi_fold_pair(a: u8, b: u8) -> bool {
    let a = a.to_ascii_lowercase();
    let b = b.to_ascii_lowercase();
    data::ASCII_MULTI_FOLDS
        .iter()
        .any(|pair| pair.len() == 2 && pair[0] == a && pair[1] == b)
}

/// One decoded character: its code point and byte length.
///
/// Upstream: `unicode.zig:234  pub const Decoded`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decoded {
    pub cp: u32,
    pub len: usize,
}

/// Decodes one character of valid UTF-8.
///
/// Upstream: `unicode.zig:237  pub inline fn decodeAt`.
pub fn decode_at(s: &[u8], i: usize) -> Decoded {
    let b = s[i];
    if b < 0x80 {
        return Decoded {
            cp: u32::from(b),
            len: 1,
        };
    }
    if b < 0xE0 {
        let cp = (u32::from(b & 0x1F) << 6) | u32::from(s[i + 1] & 0x3F);
        return Decoded { cp, len: 2 };
    }
    if b < 0xF0 {
        let cp = (u32::from(b & 0x0F) << 12)
            | (u32::from(s[i + 1] & 0x3F) << 6)
            | u32::from(s[i + 2] & 0x3F);
        return Decoded { cp, len: 3 };
    }
    let cp = (u32::from(b & 0x07) << 18)
        | (u32::from(s[i + 1] & 0x3F) << 12)
        | (u32::from(s[i + 2] & 0x3F) << 6)
        | u32::from(s[i + 3] & 0x3F);
    Decoded { cp, len: 4 }
}

/// A scanned byte sequence: its length and code point (`None` when it is an
/// invalid subpart).
///
/// Upstream: `unicode.zig:246  pub fn scan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scan {
    pub len: usize,
    pub cp: Option<u32>,
}

/// Length of the well-formed sequence at `i`, or its maximal invalid subpart
/// (Unicode 3.9 Table 3-7) when `cp` is none.
///
/// Upstream: `unicode.zig:246  pub fn scan`.
pub fn scan(s: &[u8], i: usize) -> Scan {
    let b = s[i];
    if b < 0x80 {
        return Scan {
            len: 1,
            cp: Some(u32::from(b)),
        };
    }
    let mut lo: u8 = 0x80;
    let mut hi: u8 = 0xBF;
    let (need, mut cp): (usize, u32) = match b {
        0xC2..=0xDF => (1, u32::from(b & 0x1F)),
        0xE0..=0xEF => (2, u32::from(b & 0x0F)),
        0xF0..=0xF4 => (3, u32::from(b & 0x07)),
        _ => {
            return Scan {
                len: 1,
                cp: None,
            }
        }
    };
    if b == 0xE0 {
        lo = 0xA0;
    }
    if b == 0xED {
        hi = 0x9F;
    }
    if b == 0xF0 {
        lo = 0x90;
    }
    if b == 0xF4 {
        hi = 0x8F;
    }
    for j in 1..=need {
        if i + j >= s.len() || s[i + j] < lo || s[i + j] > hi {
            return Scan { len: j, cp: None };
        }
        cp = (cp << 6) | u32::from(s[i + j] & 0x3F);
        lo = 0x80;
        hi = 0xBF;
    }
    Scan {
        len: need + 1,
        cp: Some(cp),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `unicode.zig:305  test "categories and spaces follow Unicode
    /// 16"` (the tokenizer half the regex reads).
    #[test]
    fn categories_and_spaces_follow_unicode_16() {
        assert_eq!(category(u32::from(b'A')), Category::Lu);
        assert_eq!(category(0x4E00), Category::Lo);
        assert_eq!(category(0x105C0), Category::Lo);
        assert_eq!(category(0x323B0), Category::Cn);
        assert_eq!(category(0x1F600), Category::So);
        assert_eq!(category(0x10FFFD), Category::Co);
        assert!(is_space(0x3000) && is_space(0x85) && is_space(0x2029));
        assert!(!is_space(0x200B) && !is_space(0x1C));
        assert_eq!(property_mask("l"), Some(LETTER));
        assert_eq!(property_mask("lo"), Some(bit(Category::Lo)));
        assert_eq!(property_mask("Letter"), None);
    }
}
