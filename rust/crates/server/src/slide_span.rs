//! Whole subject phrases for near-miss replacements, separate from a
//! neuron's single-word key.
//!
//! Port of `zig/src/server/slide_span.zig` (93 lines).

/// The word separators.
fn separator(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b',' | b'.' | b'!' | b'?' | b';' | b':' | b'"' | b'(' | b')')
}

/// The non-empty tokens with their byte offsets (Zig's `tokenizeAny` over
/// the separators).
fn tokens(text: &str) -> Vec<(usize, &str)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && separator(bytes[i]) {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && !separator(bytes[i]) {
            i += 1;
        }
        if start < i {
            out.push((start, &text[start..i]));
        }
    }
    out
}

/// The word without its possessive suffix (upstream slide_span.zig:6
/// bare).
fn bare(word: &str) -> &str {
    for suffix in ["'s", "\u{2019}s"] {
        if let Some(stripped) = word.strip_suffix(suffix) {
            return stripped;
        }
    }
    word
}

fn whitespace(text: &str) -> bool {
    text.bytes().all(|c| c.is_ascii_whitespace())
}

/// The complete occurrence of `key`, extended over adjacent known names
/// separated only by whitespace (upstream slide_span.zig:17 subject).
pub fn subject<'a>(question: &'a str, key: &str, names: &[&str]) -> Option<&'a str> {
    if key.is_empty() {
        return None;
    }
    let mut start: usize = 0;
    let mut end: usize = 0;
    let mut active = false;
    let mut keyed = false;
    for (at, token) in tokens(question) {
        let word = bare(token);
        let own = word.eq_ignore_ascii_case(key);
        let named = own || names.iter().any(|n| word.eq_ignore_ascii_case(n));
        if !named || !active || !whitespace(&question[end..at]) {
            if keyed {
                return Some(&question[start..end]);
            }
            active = false;
        }
        if !named {
            continue;
        }
        if !active {
            start = at;
        }
        active = true;
        end = at + word.len();
        keyed = keyed || own;
    }
    if keyed {
        Some(&question[start..end])
    } else {
        None
    }
}

/// A phrase's first complete occurrence; neither end may be inside a longer
/// name. Possessives stay outside (upstream slide_span.zig:44 find).
pub fn find(question: &str, phrase: &str) -> Option<usize> {
    if phrase.is_empty() {
        return None;
    }
    for (at, _) in tokens(question) {
        if phrase.len() > question.len() - at
            || !question[at..][..phrase.len()].eq_ignore_ascii_case(phrase)
        {
            continue;
        }
        for (rel, last) in tokens(&question[at..]) {
            let end = at + rel + bare(last).len();
            if end == at + phrase.len() {
                return Some(at);
            }
            if end > at + phrase.len() {
                break;
            }
        }
    }
    None
}

/// Replace a whole phrase once, preserving the surrounding question and any
/// possessive suffix (upstream slide_span.zig:60 replace).
pub fn replace(question: &str, phrase: &str, other: &str) -> Option<String> {
    let at = find(question, phrase)?;
    Some(format!("{}{}{}", &question[..at], other, &question[at + phrase.len()..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subject_swaps_use_a_full_named_phrase_without_changing_its_single_word_key() {
        // upstream slide_span.zig:66's test
        assert_eq!(subject("Who leads Project Aster?", "Project", &["Project", "Aster"]), Some("Project Aster"));
        assert_eq!(subject("Who founded Quillmoor Labs?", "Quillmoor", &["Quillmoor", "Labs"]), Some("Quillmoor Labs"));
        assert_eq!(subject("How long is the Golden Gate Bridge?", "Gate", &["Golden", "Gate", "Bridge"]), Some("Golden Gate Bridge"));
        assert_eq!(subject("Did Mira Solven join Project Aster?", "Aster", &["Mira", "Solven", "Project", "Aster"]), Some("Project Aster"));
        assert_eq!(subject("Who leads (Project Aster)?", "Project", &["Project", "Aster"]), Some("Project Aster"));
        assert_eq!(subject("Who leads Project, Aster?", "Project", &["Project", "Aster"]), Some("Project"));
        assert_eq!(subject("Who leads project ASTER?", "Project", &["Project", "Aster"]), Some("project ASTER"));
        assert_eq!(subject("Who leads Project\tAster?", "Project", &["Project", "Aster"]), Some("Project\tAster"));
        assert_eq!(subject("Who is the Quality lead of Project Aster?", "Quality", &["Quality", "Project", "Aster"]), Some("Quality"));
        assert_eq!(subject("What's my sister's name?", "sister", &[]), Some("sister"));
        assert_eq!(subject("Who leads Asterion?", "Aster", &["Aster"]), None);
    }

    #[test]
    fn whole_phrase_replacement_preserves_possessives_and_skips_longer_names() {
        // upstream slide_span.zig:80's test
        assert_eq!(
            replace("Who leads Project Aster?", "Project Aster", "Project Boreal").unwrap(),
            "Who leads Project Boreal?"
        );
        assert_eq!(
            replace("Who is Project Aster's lead?", "Project Aster", "Project Boreal").unwrap(),
            "Who is Project Boreal's lead?"
        );
        assert_eq!(
            replace("Who is Project Aster\u{2019}s lead?", "Project Aster", "Project Boreal").unwrap(),
            "Who is Project Boreal\u{2019}s lead?"
        );
        assert_eq!(
            replace("Compare Asterion and Aster.", "Aster", "Boreal").unwrap(),
            "Compare Asterion and Boreal."
        );
        assert_eq!(
            replace("Who leads (PROJECT ASTER)?", "Project Aster", "Project Boreal").unwrap(),
            "Who leads (Project Boreal)?"
        );
        assert_eq!(replace("Who leads Project Asterion?", "Project Aster", "Project Boreal"), None);
        assert_eq!(replace("Who leads Project, Aster?", "Project Aster", "Project Boreal"), None);
        assert_eq!(replace("Who leads Aster?", "ster", "Boreal"), None);
        assert_eq!(replace("Who leads Aster?", "Aster", "Bracken").unwrap(), "Who leads Bracken?");
    }
}
