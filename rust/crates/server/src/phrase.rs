//! Phrase search with ASCII casing and the seven Spanish accented-capital
//! pairs, preserving UTF-8 byte offsets.
//!
//! Port of `zig/src/server/cortheon/phrase.zig` (45 lines).

/// The ASCII lowercase of a byte.
fn ascii_lower(c: u8) -> u8 {
    if c.is_ascii_uppercase() {
        c + 0x20
    } else {
        c
    }
}

/// `needle`'s byte at `i` folded: ASCII case, or an accented capital's
/// lowercase after its 0xc3 lead (upstream phrase.zig:31 fold).
fn fold(text: &[u8], i: usize) -> u8 {
    let c = text[i];
    if i > 0 && text[i - 1] == 0xc3 {
        return match c {
            0x81 | 0x89 | 0x8d | 0x93 | 0x9a | 0x9c | 0x91 => c + 0x20,
            _ => ascii_lower(c),
        };
    }
    ascii_lower(c)
}

/// The first byte position at or past `from` where `needle` occurs
/// case-insensitively, preserving the UTF-8 byte offsets (upstream
/// phrase.zig:4 findIgnoreCasePos).
pub fn find_ignore_case_pos(text: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from > text.len() || needle.len() > text.len() {
        return None;
    }
    let ascii = needle.iter().all(|c| c.is_ascii());
    if ascii {
        // Zig's ascii find: the byte-wise case-insensitive search
        if from > text.len() {
            return None;
        }
        (from..=text.len().saturating_sub(needle.len())).find(|&at| {
            text[at..][..needle.len()]
                .iter()
                .zip(needle)
                .all(|(a, b)| a.eq_ignore_ascii_case(b))
        })
    } else {
        if needle.len() > text.len() {
            return None;
        }
        let mut at = from;
        while at + needle.len() <= text.len() {
            if (0..needle.len()).all(|i| fold(&text[at..], i) == fold(needle, i)) {
                return Some(at);
            }
            at += 1;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_seven_spanish_pairs_match_in_either_direction_and_preserve_the_byte_offset() {
        // upstream phrase.zig:19's test
        for pair in [
            ("Á", "á"),
            ("É", "é"),
            ("Í", "í"),
            ("Ó", "ó"),
            ("Ú", "ú"),
            ("Ü", "ü"),
            ("Ñ", "ñ"),
        ] {
            assert_eq!(find_ignore_case_pos(pair.0.as_bytes(), 0, pair.1.as_bytes()), Some(0));
            assert_eq!(find_ignore_case_pos(pair.1.as_bytes(), 0, pair.0.as_bytes()), Some(0));
        }
        assert_eq!(
            find_ignore_case_pos("¿ÚLTIMA versión?".as_bytes(), 0, "última VERSIÓN".as_bytes()),
            Some(2)
        );
        assert_eq!(
            find_ignore_case_pos("¿ÚLTIMA versión?".as_bytes(), 3, "última VERSIÓN".as_bytes()),
            None
        );
    }

    #[test]
    fn ascii_behavior_other_accents_and_malformed_utf8_remain_distinct() {
        // upstream phrase.zig:31's test
        assert_eq!(
            find_ignore_case_pos(b"see RELEASE Notes", 0, b"release notes"),
            Some(4)
        );
        assert_eq!(find_ignore_case_pos("À".as_bytes(), 0, "à".as_bytes()), None);
        assert_eq!(find_ignore_case_pos("é".as_bytes(), 0, b"e"), None);
        assert_eq!(find_ignore_case_pos(b"\xc3", 0, "á".as_bytes()), None);
        assert_eq!(find_ignore_case_pos(b"\x81", 0, "á".as_bytes()), None);
        assert_eq!(find_ignore_case_pos("Á".as_bytes(), 1, b"\xa1"), None);
    }
}
