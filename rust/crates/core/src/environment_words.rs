//! Word, word-set and comma-list shapes that the environment registry checks
//! for a row.
//!
//! Port of `zig/src/platform/environment_words.zig` (54 lines).

use crate::environment::{Error, Rule};

fn trimmed(s: &str) -> &str {
    s.trim_matches(' ')
}

/// Whether two texts match under the row's case rules (environment_words.zig:5).
pub fn equal(r: &Rule, a: &str, b: &str) -> bool {
    if r.fold || r.ignore_case {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

/// A word-set's bits (environment_words.zig:9).
///
/// # Errors
/// An unknown word or a wrong entry count.
pub fn word_set(r: &Rule, text: &str) -> Result<u64, Error> {
    if r.set_switch {
        if text == "0" {
            return Ok(0);
        }
        if text == "1" {
            return Ok((1u64 << r.words.len()) - 1);
        }
    }
    let mut bits: u64 = 0;
    let mut count: usize = 0;
    for token in text.split(|c| r.split.contains(c)) {
        if token.is_empty() {
            continue;
        }
        let v = trimmed(token);
        let mut found = false;
        for (i, word) in r.words.iter().enumerate() {
            if equal(r, v, word) {
                bits |= 1u64 << i;
                found = true;
                break;
            }
        }
        if !found {
            return Err(Error);
        }
        count += 1;
    }
    if r.items != 0 && count != r.items {
        return Err(Error);
    }
    Ok(bits)
}

/// A comma-separated list's nonblank entries, one to the row's `max`, without
/// control characters: their count (environment_words.zig:29).
///
/// # Errors
/// A control character, no entry, or more than `max`.
pub fn name_count(r: &Rule, text: &str) -> Result<u64, Error> {
    if text.chars().any(|c| c < '\u{20}' || c == '\u{7f}') {
        return Err(Error);
    }
    let mut n: u64 = 0;
    for w in text.split(',') {
        if !trimmed(w).is_empty() {
            n += 1;
        }
    }
    if n == 0 || n > r.max {
        return Err(Error);
    }
    Ok(n)
}

/// A comma-separated `a:b` list's shape: one to `max` entries, each a colon
/// between nonblank sides (environment_words.zig:39).
///
/// # Errors
/// A control character, a missing or repeated colon, a blank side, or more
/// than `max`.
pub fn pair_count(r: &Rule, text: &str) -> Result<u64, Error> {
    if text.chars().any(|c| c < '\u{20}' || c == '\u{7f}') {
        return Err(Error);
    }
    let mut n: u64 = 0;
    for w in text.split(',') {
        n += 1;
        let Some(at) = w.find(':') else {
            return Err(Error);
        };
        if w[at + 1..].contains(':') {
            return Err(Error);
        }
        if trimmed(&w[..at]).is_empty() || trimmed(&w[at + 1..]).is_empty() {
            return Err(Error);
        }
    }
    if n > r.max {
        return Err(Error);
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule() -> Rule {
        Rule {
            words: &["alpha", "beta"],
            max: 3,
            ..Rule::DEFAULT
        }
    }

    /// The word set reads each word to its bit, the switch fills them all, and
    /// an unknown word refuses (environment_words.zig:9).
    #[test]
    fn the_word_set_sets_a_bit_a_word() {
        let r = rule();
        assert_eq!(word_set(&r, "alpha,beta").unwrap(), 0b11);
        assert_eq!(word_set(&r, "beta").unwrap(), 0b10);
        // an any-of separator set: comma and space both split
        assert_eq!(word_set(&r, "alpha beta").unwrap(), 0b11);
        assert_eq!(word_set(&r, "garbage").unwrap_err(), Error);
        let switched = Rule {
            set_switch: true,
            ..r
        };
        assert_eq!(word_set(&switched, "0").unwrap(), 0);
        assert_eq!(word_set(&switched, "1").unwrap(), 0b11);
        // the exact entry count
        let two = Rule { items: 2, ..r };
        assert_eq!(word_set(&two, "alpha").unwrap_err(), Error);
        // case folding
        let folded = Rule {
            ignore_case: true,
            ..r
        };
        assert_eq!(word_set(&folded, "ALPHA").unwrap(), 0b01);
    }

    /// A name list counts nonblank entries and refuses control characters or
    /// an empty/oversized one (environment_words.zig:29).
    #[test]
    fn the_name_count_bounds_and_cleans() {
        let r = rule();
        assert_eq!(name_count(&r, "a, b").unwrap(), 2);
        assert_eq!(name_count(&r, "a,,b,").unwrap(), 2);
        assert_eq!(name_count(&r, "").unwrap_err(), Error);
        assert_eq!(name_count(&r, "a,b,c,d").unwrap_err(), Error);
        assert_eq!(name_count(&r, "a\u{1}b").unwrap_err(), Error);
    }

    /// A pair list needs one colon with nonblank sides in each entry
    /// (environment_words.zig:39).
    #[test]
    fn the_pair_count_checks_each_colon() {
        let r = rule();
        assert_eq!(pair_count(&r, "a:1,b:2").unwrap(), 2);
        assert_eq!(pair_count(&r, "a").unwrap_err(), Error);
        assert_eq!(pair_count(&r, "a::1").unwrap_err(), Error);
        assert_eq!(pair_count(&r, ":1").unwrap_err(), Error);
        assert_eq!(pair_count(&r, "a:1,b:2,c:3,d:4").unwrap_err(), Error);
    }
}
