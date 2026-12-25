//! A question's subject as a lesson reads it: its words, the row of
//! their last token, and others of its kind.
//!
//! Port of `zig/src/server/slide_subject.zig` (392 lines). The pure
//! subject-word helpers and their tests are ported here; the server
//! calls (`subjectOf`, `subjectRow`, `valueRow`, `kindsOf`, `kindsList`)
//! ride `slide_ask` and the tokenizer once the model harness is wired.

use crate::slide_whom;

const UNKEYED: [&str; 36] = [
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "you", "your", "yours", "it",
    "its", "this", "that", "these", "those", "what", "which", "who", "whom", "whose", "where",
    "when", "why", "how", "do", "does", "did", "is", "are", "am", "was", "like", "likes",
];

const SMALL: [&str; 14] = [
    "the", "a", "an", "of", "on", "in", "at", "to", "for", "by", "with", "from", "and", "or",
];

const OPENERS: [&str; 9] = ["any", "every", "each", "all", "some", "no", "the", "a", "an"];

fn is_small(word: &str) -> bool {
    SMALL.contains(&word)
}

fn is_unkeyed(word: &str) -> bool {
    UNKEYED.iter().any(|u| word.eq_ignore_ascii_case(u))
}

fn opener(word: &str) -> bool {
    OPENERS.iter().any(|w| word.eq_ignore_ascii_case(w))
}

/// The word a subject phrase keys on: the possessor before "'s" ("my
/// sister's name": sister), else its last word (upstream
/// `slide_subject.zig:23 subjectWord`).
pub fn subject_word(phrase: &str) -> &str {
    let mut last = "";
    let mut owner: Option<&str> = None;
    for w in phrase
        .split([' ', '\t'])
        .filter(|w| !w.is_empty())
    {
        for mark in ["'s", "\u{2019}s"] {
            if let Some(base) = w.strip_suffix(mark) {
                owner = Some(base);
            }
        }
        last = w;
    }
    let raw = owner.unwrap_or(last);
    let word = trim_punct(raw);
    if is_unkeyed(word) || slide_whom::own_word(word) {
        return "";
    }
    word
}

fn trim_punct(w: &str) -> &str {
    w.trim_matches(['.', ',', '!', '?', ';', ':', '\'', '"'])
}

fn possessor(w: &str) -> &str {
    for mark in ["'s", "\u{2019}s"] {
        if let Some(base) = w.strip_suffix(mark) {
            return base;
        }
    }
    w
}

/// Whether `word` is a number group: digits joined by a space, thin space,
/// no-break space or comma (upstream `slide_subject.zig:295 numbering`).
fn numbering(word: &str) -> bool {
    let mut i = 0usize;
    let bytes = word.as_bytes();
    let mut groups = 0usize;
    while i < bytes.len() {
        if !bytes[i].is_ascii_digit() {
            return false;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        groups += 1;
        if i == bytes.len() {
            break;
        }
        let rest = &word[i..];
        let sep = if rest.starts_with('\u{2009}') {
            '\u{2009}'.len_utf8()
        } else if rest.starts_with('\u{00A0}') {
            '\u{00A0}'.len_utf8()
        } else if bytes[i] == b' ' || bytes[i] == b',' {
            1
        } else {
            return false;
        };
        i += sep;
        if i == bytes.len() || !bytes[i].is_ascii_digit() {
            return false;
        }
    }
    groups > 0
}

/// The words of a fact's subject phrase a question can name it by
/// (upstream `slide_subject.zig:40 subjectWords`).
pub fn subject_words(phrase: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut first = true;
    for raw in phrase.split([' ', '\t', '\r', '\n']).filter(|w| !w.is_empty()) {
        let opening = first;
        first = false;
        let word = possessor(trim_punct(raw));
        if word.chars().count() < 2 || slide_whom::own_word(word) {
            continue;
        }
        if numbering(word) {
            continue;
        }
        if opening && opener(word) {
            continue;
        }
        if is_unkeyed(word) || is_small(word) {
            continue;
        }
        out.push(word.to_string());
    }
    out
}

/// The subject words a third or more of the fact's questions say
/// (upstream `slide_subject.zig:58 asked`).
pub fn asked(words: &[String], qs: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for w in words {
        let said = qs
            .iter()
            .filter(|q| !word_in(std::slice::from_ref(w), q).is_empty())
            .count();
        if qs.is_empty() {
            continue;
        }
        if 3 * said >= qs.len() && said > 0 {
            out.push(w.clone());
        }
    }
    out
}

/// The subject's proper names: written with a capital past a sentence's
/// first word, or opening the fact (upstream `slide_subject.zig:69
/// named`).
pub fn named(words: &[String], fact: &str, qs: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for w in words {
        let mut proper = capital_inside(fact, w) || opens(fact, w);
        for q in qs {
            proper = proper || capital_inside(q, w);
        }
        if proper {
            out.push(w.clone());
        }
    }
    out
}

/// Whether `text` opens with `word` written with a capital (upstream
/// `slide_subject.zig:80 opens`).
fn opens(text: &str, word: &str) -> bool {
    let mut it = text.split([' ', '\t', '\r', '\n', ',', '.', '!', '?', ';', ':', '"', '(', ')']);
    let Some(raw) = it.find(|t| !t.is_empty()) else {
        return false;
    };
    let first = possessor(raw);
    first == word
        && first
            .as_bytes()
            .first()
            .is_some_and(|b| b.is_ascii_uppercase())
}

/// A fact's subject words (upstream `slide_subject.zig:87 factSubject`).
pub fn fact_subject(
    phrase: &str,
    fact: &str,
    qs: &[String],
    document: bool,
) -> Vec<String> {
    let words = phrase_subject(phrase, fact, qs, document);
    if !document && !named_by_half(&words, fact, qs) {
        return Vec::new();
    }
    words
}

/// Whether at least half of the questions that do not ask yes or no name
/// the subject (upstream `slide_subject.zig:95 namedByHalf`).
fn named_by_half(words: &[String], fact: &str, qs: &[String]) -> bool {
    let proper = named(words, fact, qs);
    let mut open = 0usize;
    let mut said = 0usize;
    for q in qs {
        if !slide_whom::yes_no(q) {
            open += 1;
            said += usize::from(names(&proper, words, q));
        }
    }
    2 * said >= open
}

fn phrase_subject(phrase: &str, fact: &str, qs: &[String], document: bool) -> Vec<String> {
    let own = subject_words(before_verb(phrase));
    if !document && slide_whom::user_opens(phrase) {
        return asked(&own, qs);
    }
    let proper = named(&own, fact, qs);
    let wider = if document {
        proper_words(&own, fact)
    } else {
        own.clone()
    };
    let theirs = asked(&wider, qs);
    if proper.is_empty() {
        return theirs;
    }
    let kept = asked(&own, qs);
    for w in &kept {
        for p in &proper {
            if w == p {
                return kept;
            }
        }
    }
    if !opens(fact, &proper[0]) && !theirs.is_empty() {
        return theirs;
    }
    proper
}

/// A subject phrase up to its verb (upstream `slide_subject.zig:122
/// beforeVerb`).
fn before_verb(phrase: &str) -> &str {
    let mut end = phrase.len();
    for v in [" is ", " are ", " was ", " were ", " has ", " have "] {
        if let Some(at) = find_ignore_case(phrase, v) {
            if at > 0 {
                end = end.min(at);
            }
        }
    }
    &phrase[..end]
}

fn find_ignore_case(hay: &str, needle: &str) -> Option<usize> {
    let (h, n) = (hay.as_bytes(), needle.as_bytes());
    if n.is_empty() {
        return Some(0);
    }
    if n.len() > h.len() {
        return None;
    }
    (0..=h.len() - n.len()).find(|&at| {
        h[at..at + n.len()]
            .iter()
            .zip(n)
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
    })
}

/// The fact's own capitalised words, which join its subject's when its
/// questions say them too (upstream `slide_subject.zig:131
/// properWords`).
pub fn proper_words(phrase_words: &[String], fact: &str) -> Vec<String> {
    let mut out: Vec<String> = phrase_words.to_vec();
    let mut first = true;
    for raw in fact
        .split([' ', '\t', '\r', '\n', ',', '.', '!', '?', ';', ':', '"', '(', ')'])
        .filter(|t| !t.is_empty())
    {
        let opening = first;
        first = false;
        let w = possessor(raw);
        if w.chars().count() < 2
            || !w
                .as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_uppercase())
            || slide_whom::own_word(w)
        {
            continue;
        }
        if opening && opener(w) {
            continue;
        }
        if is_unkeyed(w) || is_small(w) {
            continue;
        }
        if out.iter().any(|x| x.eq_ignore_ascii_case(w)) {
            continue;
        }
        out.push(w.to_string());
    }
    out
}

/// Whether `text` says `word` with a capital letter anywhere past its
/// first word (upstream `slide_subject.zig:150 capitalInside`).
fn capital_inside(text: &str, word: &str) -> bool {
    let mut it = text
        .split([' ', '\t', '\r', '\n', ',', '.', '!', '?', ';', ':', '"', '(', ')'])
        .filter(|t| !t.is_empty());
    if it.next().is_none() {
        return false;
    }
    for raw in it {
        let bare = possessor(raw);
        if bare.eq_ignore_ascii_case(word)
            && bare
                .as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_uppercase())
        {
            return true;
        }
    }
    false
}

/// Whether `question` names the subject (upstream `slide_subject.zig:161
/// names`).
pub fn names(proper: &[String], words: &[String], question: &str) -> bool {
    !word_in(if !proper.is_empty() { proper } else { words }, question).is_empty()
}

/// The word a question keys on (upstream `slide_subject.zig:166 keyWord`).
pub fn key_word(words: &[String], proper: &[String], question: &str) -> String {
    if proper.is_empty() {
        return word_in(words, question);
    }
    for raw in question
        .split([' ', '\t', '\r', '\n', ',', '.', '!', '?', ';', ':', '"'])
        .filter(|w| !w.is_empty())
    {
        let bare = possessor(raw);
        for p in proper {
            if bare.eq_ignore_ascii_case(p) {
                return p.clone();
            }
        }
    }
    String::new()
}

/// The last of `words` that `question` says as a whole word (any case), or
/// "" when it says none (upstream `slide_subject.zig:177 wordIn`).
pub fn word_in(words: &[String], question: &str) -> String {
    let mut found = String::new();
    for raw in question
        .split([' ', '\t', '\r', '\n', ',', '.', '!', '?', ';', ':', '"'])
        .filter(|w| !w.is_empty())
    {
        let bare = possessor(raw);
        for word in words {
            if bare.eq_ignore_ascii_case(word) {
                found = word.clone();
            } else if one_or_many(bare, word) {
                found = bare.to_string();
            }
        }
    }
    found
}

/// Whether two words are one in the singular and the plural (upstream
/// `slide_subject.zig:192 oneOrMany`).
fn strip_plural(w: &str) -> &str {
    if w.len() > 3 && w.as_bytes()[w.len() - 1].eq_ignore_ascii_case(&b's') {
        &w[..w.len() - 1]
    } else {
        w
    }
}

fn one_or_many(x: &str, y: &str) -> bool {
    let a = strip_plural(x);
    let b = strip_plural(y);
    a.len() >= 3 && a.eq_ignore_ascii_case(b)
}

/// What a question asks about, word for word as it says it, as the model
/// names it (None: not found in it) (upstream `slide_subject.zig:14
/// subjectOf`).
pub fn subject_of(
    state: &crate::state::AppState,
    q: &str,
) -> Result<Option<String>, crate::errors::Refused> {
    let prompt = crate::slide_prompts::SUBJECT_PROMPT.replace("{s}", q);
    let said = crate::slide_ask::ask_base(state, None, &prompt, 16)?;
    let subject = said
        .content
        .trim_matches([' ', '\t', '\r', '\n', '"', '\'', '.', '?', '*']);
    if subject.chars().count() < 2 {
        return Ok(None);
    }
    let Some(at) = find_ignore_case(q, subject) else {
        return Ok(None);
    };
    if !q.is_char_boundary(at) || !q.is_char_boundary(at + subject.len()) {
        return Ok(None);
    }
    Ok(Some(q[at..at + subject.len()].to_string()))
}

/// The row of `word`'s last token in an example's question, before its
/// reply (a recall line's is passed over); else 0 (upstream
/// `slide_subject.zig:317 subjectRow`).
pub fn subject_row(
    state: &crate::state::AppState,
    ex: &crate::slide_lesson::Example,
    word: &str,
) -> u32 {
    if word.is_empty() {
        return 0;
    }
    let Some(text) = state.text.as_ref() else {
        return 0;
    };
    let end = ex.start.min(ex.decide as usize);
    for lead in [" ", ""] {
        let toks = text.tokenizer.encode(&format!("{lead}{word}"));
        if toks.is_empty() || toks.len() > end {
            continue;
        }
        let mut at = end;
        while at >= toks.len() {
            if ex.ids[at - toks.len()..at] == toks[..] {
                return (at - 1) as u32;
            }
            at -= 1;
        }
    }
    0
}

/// The row before `value` (a short answer) first appears in an
/// example's answer, as written or its first word; else 0 (upstream
/// `slide_subject.zig:330 valueRow`).
pub fn value_row(
    state: &crate::state::AppState,
    ex: &crate::slide_lesson::Example,
    value: &str,
) -> u32 {
    let v = value.trim_matches([' ', '\t', '\r', '\n', '"', '\'', '.', '*']);
    if v.is_empty() || ex.start == 0 || v.matches(' ').count() > 3 {
        return 0;
    }
    let Some(text) = state.text.as_ref() else {
        return 0;
    };
    let first = v.split([' ', ',']).next().unwrap_or(v);
    let mut turned: Vec<char> = v.chars().collect();
    if let Some(c) = turned.first_mut() {
        *c = if c.is_ascii_uppercase() {
            c.to_ascii_lowercase()
        } else {
            c.to_ascii_uppercase()
        };
    }
    let turned: String = turned.into_iter().collect();
    let turned_first: String = turned.chars().take(first.chars().count()).collect();
    for form in [v, turned.as_str(), first, turned_first.as_str()] {
        for lead in [" ", ""] {
            let toks = text.tokenizer.encode(&format!("{lead}{form}"));
            if toks.is_empty() {
                continue;
            }
            let mut at = ex.start;
            while at + toks.len() <= ex.ids.len() {
                if ex.ids[at..at + toks.len()] == toks[..] {
                    return (at - 1) as u32;
                }
                at += 1;
            }
        }
    }
    0
}

/// A question with its subject swapped for others of the same kind, as
/// the model names that kind (upstream `slide_subject.zig:346 kindsOf`).
pub fn kinds_of(
    state: &crate::state::AppState,
    q: &str,
    subject: &str,
) -> Result<Vec<String>, crate::errors::Refused> {
    if crate::slide_span::find(q, subject).is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for kind in kinds_list(state, subject)? {
        if let Some(other) = crate::slide_span::replace(q, subject, &kind) {
            out.push(other);
        }
    }
    Ok(out)
}

/// Six other things of `subject`'s kind at most, as the model names
/// them (upstream `slide_subject.zig:355 kindsList`).
pub fn kinds_list(
    state: &crate::state::AppState,
    subject: &str,
) -> Result<Vec<String>, crate::errors::Refused> {
    let prompt = crate::slide_prompts::KINDS_PROMPT.replace("{s}", subject);
    let listed = crate::slide_ask::ask_base(state, None, &prompt, 64)?;
    let mut out = Vec::new();
    for line in listed.content.split(['\r', '\n']) {
        let kind = line
            .trim_start_matches(['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.', ')', '-', '*', ' ', '\t'])
            .trim_matches([' ', '\t', '"', '\'', '.']);
        if kind.chars().count() < 2
            || kind.eq_ignore_ascii_case(subject)
            || kind.contains('?')
        {
            continue;
        }
        out.push(kind.to_string());
        if out.len() == 6 {
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_subject.zig` "a fact's subject words, and the last of
    /// them a question says".
    #[test]
    fn a_facts_subject_words_and_the_last_of_them_a_question_says() {
        let words = subject_words("Quillmoor Labs");
        assert_eq!(words.len(), 2);
        assert_eq!(word_in(&words, "When was Quillmoor Labs founded?"), "Labs");
        assert_eq!(word_in(&words, "Who is Quillmoor's CTO?"), "Quillmoor");
        assert_eq!(word_in(&words, "Who founded the company?"), "");
        let mine = subject_words("My sister");
        assert_eq!(mine.len(), 1);
        assert_eq!(word_in(&mine, "What is my sister's name?"), "sister");
        assert_eq!(
            word_in(&["eyes".to_string()], "What is my eye colour?"),
            "eye"
        );
        assert_eq!(
            word_in(&["eyes".to_string()], "What is my favourite colour?"),
            ""
        );
        let pies = subject_words("Mój pies");
        assert_eq!(pies, vec!["pies"]);
        let ran = subject_words("Quillmoor Labs team chat runs on Zulip");
        let qs = vec![
            "What does Quillmoor use for team chat?".to_string(),
            "Which app does the Quillmoor Labs team chat on?".to_string(),
            "Where is Quillmoor's team chat?".to_string(),
        ];
        let own = asked(&ran, &qs);
        assert_eq!(own.len(), 4);
        let proper = named(
            &own,
            "Quillmoor Labs team chat runs on Zulip.",
            &qs,
        );
        assert_eq!(proper.len(), 2);
        assert!(names(
            &proper,
            &own,
            "Which day does the Quillmoor engineering team deploy?"
        ));
        assert!(!names(&proper, &own, "When does the team deploy?"));
        assert_eq!(
            key_word(&own, &proper, "What time does the Quillmoor Labs team deploy?"),
            "Quillmoor"
        );
        assert_eq!(
            key_word(&own, &proper, "What time does the Quillmoor team deploy?"),
            "Quillmoor"
        );
        let none = named(
            &mine,
            "My sister is called Ana.",
            &["What is my sister's name?".to_string()],
        );
        assert_eq!(none.len(), 0);
        assert!(names(&none, &mine, "What is my sister's name?"));
        assert_eq!(
            key_word(&mine, &none, "What is my sister's name?"),
            "sister"
        );
        let more = proper_words(&mine, "My sister is called Ana.");
        assert_eq!(more.len(), 2);
    }

    /// Mirrors `slide_subject.zig` "a fact's subject keeps its own proper
    /// names; a phrase without any takes the fact's".
    #[test]
    fn a_facts_subject_keeps_its_own_proper_names() {
        let other_way = vec![
            "Who founded Quillmoor Labs?".to_string(),
            "Who started Quillmoor Labs?".to_string(),
            "Who is behind Quillmoor Labs?".to_string(),
        ];
        let robot = fact_subject(
            "Our company's warehouse robot is called Pebble",
            "Our company's warehouse robot is called Pebble.",
            &[
                "What is our warehouse robot called?".to_string(),
                "What's the name of the company's robot?".to_string(),
                "What is my robot, Pebble, called?".to_string(),
            ],
            false,
        );
        assert!(!robot.iter().any(|w| w == "Pebble"));
        let odile = fact_subject(
            "Odile Marchetti",
            "Odile Marchetti founded Quillmoor Labs.",
            &other_way,
            true,
        );
        assert_eq!(odile.len(), 2);
        assert_eq!(odile[0], "Odile");
        let chat = vec![
            "What does Quillmoor use for team chat?".to_string(),
            "Which app runs the Quillmoor team chat?".to_string(),
            "Where is the Quillmoor team chat?".to_string(),
        ];
        let words = fact_subject(
            "team chat",
            "Quillmoor Labs team chat runs on Zulip.",
            &chat,
            true,
        );
        let proper = named(
            &words,
            "Quillmoor Labs team chat runs on Zulip.",
            &chat,
        );
        assert_eq!(key_word(&words, &proper, &chat[0]), "Quillmoor");
        assert!(!words.iter().any(|w| w == "Zulip"));
        let rota = vec![
            "Who manages the Quillmoor Labs support rota?".to_string(),
            "Who runs Quillmoor's support rota?".to_string(),
            "Who is in charge of the Quillmoor support rota?".to_string(),
            "Who is Ines Calloway?".to_string(),
        ];
        let ines = fact_subject(
            "Ines Calloway",
            "The Quillmoor Labs support rota is managed by Ines Calloway.",
            &rota,
            true,
        );
        assert_eq!(ines[0], "Quillmoor");
        let dog = vec![
            "What is my dog called?".to_string(),
            "What is Ginger's name?".to_string(),
            "What is my dog's name, Ginger?".to_string(),
        ];
        let told = fact_subject("My dog", "My dog is called Ginger.", &dog, false);
        assert_eq!(told, vec!["dog"]);
        let home = vec![
            "Where do I live?".to_string(),
            "Which city is my home?".to_string(),
            "Where is my home?".to_string(),
            "What city am I from?".to_string(),
        ];
        assert!(fact_subject(
            "I live in Bristol",
            "I live in Bristol.",
            &home,
            false
        )
        .is_empty());
        let car = vec![
            "What car do I drive?".to_string(),
            "Which make do I drive?".to_string(),
            "What is my car?".to_string(),
        ];
        assert_eq!(
            fact_subject("I drive a Volvo", "I drive a Volvo.", &car, false),
            vec!["drive"]
        );
        let nuts = vec![
            "What am I allergic to?".to_string(),
            "Am I allergic to anything?".to_string(),
            "What can't I eat?".to_string(),
        ];
        assert_eq!(
            fact_subject(
                "I am allergic to peanuts",
                "I am allergic to peanuts.",
                &nuts,
                false
            ),
            vec!["allergic"]
        );
    }

    /// Mirrors `slide_subject.zig` "a told fact's subject that most of its
    /// open questions never name is none".
    #[test]
    fn a_told_facts_subject_most_open_questions_never_name_is_none() {
        let qs = vec![
            "What do I contribute to?".to_string(),
            "Which project do I contribute to?".to_string(),
            "Do I contribute to TensorFold?".to_string(),
            "Is TensorFold something I work on?".to_string(),
            "What is the name of the project I support?".to_string(),
        ];
        assert!(fact_subject("TensorFold", "I contribute to TensorFold.", &qs, false).is_empty());
        let told = vec![
            "What is my dog called?".to_string(),
            "Is my dog called Ginger?".to_string(),
            "What did I name my dog?".to_string(),
            "What is the name of my pet?".to_string(),
        ];
        assert_eq!(
            fact_subject("My dog", "My dog is called Ginger.", &told, false),
            vec!["dog"]
        );
    }

    /// Mirrors `slide_subject.zig` "a fact's subject is never a number group
    /// or a sentence-opening determiner".
    #[test]
    fn a_facts_subject_is_never_a_number_group_or_opener() {
        for amount in ["12 500", "12\u{2009}500", "12\u{00A0}500"] {
            let fact = format!("W spółce Ortelka faktury powyżej {amount} zł wymagają drugiego podpisu.");
            let qs = vec![
                format!("Czy {amount} to limit?"),
                "Kiedy potrzebny jest podpis?".to_string(),
                "Kto podpisuje umowę?".to_string(),
            ];
            let words = fact_subject(&fact, &fact, &qs, true);
            assert_eq!(words, vec!["Ortelka"]);
        }
        for amount in ["12 500", "12\u{2009}500", "12\u{00A0}500", "12,500"] {
            assert!(subject_words(amount).is_empty());
        }
        let en = "Any invoice above 7,400 euros requires a second signature by Brightwell Logistics.";
        let none = vec![
            "Who signed the agreement?".to_string(),
            "When was the agreement signed?".to_string(),
            "Where was the agreement signed?".to_string(),
        ];
        let words = fact_subject(en, en, &none, true);
        assert_eq!(words, vec!["Brightwell", "Logistics"]);
    }
}
