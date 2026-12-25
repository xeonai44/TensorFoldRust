//! A lesson's words: questions and answers read from replies; whether a
//! reply recalls, leaks, changes or loops.
//!
//! Port of `zig/src/server/slide_words.zig` (537 lines), over the
//! lesson's text units. The allocations return owned Vecs (upstream's
//! arena slices).

use crate::slide_units::{ends_sentence, punctuation, says, sentence_end, unspaced, Units, DELIMITERS};

/// an answer's words at most (upstream slide_words.zig:13 max_words)
const MAX_WORDS: usize = 25;

/// Lines that read as one short question, numbering and bullets gone,
/// without repeats (upstream slide_words.zig:16 questions).
pub fn questions(text: &str, n: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in text.split('\n') {
        let line = unmark(raw);
        let is_question = line.ends_with(['?', '\u{ff1f}']);
        if !is_question || words(&line) < 2 || words(&line) > 20 {
            continue;
        }
        if !out.iter().any(|seen| seen == &line) {
            out.push(line.clone());
        }
        if out.len() == n {
            break;
        }
    }
    out
}

/// Up to n numbered or bulleted lines, numbering and bullets gone,
/// empty lines skipped (upstream slide_words.zig:34 numbered).
pub fn numbered(text: &str, n: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in text.split('\n') {
        let line = unmark(raw);
        if line.is_empty() {
            continue;
        }
        out.push(line.clone());
        if out.len() == n {
            break;
        }
    }
    out
}

/// A line without its list number or bullet, spaces, quotes and bold
/// marks (upstream slide_words.zig:49 unmark).
pub fn unmark(raw: &str) -> String {
    let mut line = raw.trim_matches([' ', '\t', '\r']);
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    let lb = line.as_bytes();
    if digits > 0 && digits < lb.len() && (lb[digits] == b'.' || lb[digits] == b')') {
        line = &line[digits + 1..];
    } else if !line.is_empty() && (line.starts_with('-') || line.starts_with('*')) {
        line = &line[1..];
    }
    line.trim_matches([' ', '\t', '"', '*']).to_string()
}

/// An answer kept only when it is one or two finished sentences of at
/// most max_words; never repaired (upstream slide_words.zig:63 clean).
pub fn clean(text: &str) -> Option<String> {
    let t = text.trim_matches([' ', '\t', '\r', '\n']);
    let bytes = t.as_bytes();
    let mut ends = 0usize;
    let mut cut = t.len();
    let mut i = 0usize;
    while i < t.len() {
        let end = sentence_end(bytes, i);
        i += if end > 0 { end } else { 1 };
        if end == 0 {
            continue;
        }
        ends += 1;
        if ends == 2 {
            cut = i;
            break;
        }
    }
    let kept = &t[..cut];
    if kept.is_empty() || !ends_sentence(kept.as_bytes()) || words(kept) > MAX_WORDS {
        return None;
    }
    Some(kept.to_string())
}

/// Whether `reply` says a word of `fact` that neither `question` nor
/// `before` says, other than an everyday one (upstream slide_words.zig
/// :80 tells).
pub fn tells(fact: &str, question: &str, before: &str, reply: &str) -> bool {
    for u in Units::new(fact) {
        if !u.marked()
            || everyday(&u.word)
            || says(question, &u.word)
            || says(before, &u.word)
        {
            continue;
        }
        if says(reply, &u.word) {
            return true;
        }
    }
    false
}

/// A word any reply may say in passing: "If you'd like, I can help"
/// tells nothing of "I like blue." (upstream slide_words.zig:90
/// everyday).
fn everyday(word: &str) -> bool {
    [
        "like", "likes", "love", "loves", "know", "knows", "told", "tell", "said", "think",
        "want", "really",
    ]
    .contains(&word)
}

/// Whether `reply` says every answer word the fact supplied, or half its
/// character pairs (a pair can straddle a particle) (upstream
/// slide_words.zig:99 recalls).
pub fn recalls(fact: &str, question: &str, answer: &str, reply: &str) -> bool {
    let mut key = 0usize;
    let mut pairs = 0usize;
    let mut found = 0usize;
    for u in Units::new(answer) {
        if !u.marked() || !says(fact, &u.word) || says(question, &u.word) {
            continue;
        }
        key += 1;
        let there = says(reply, &u.word);
        if !u.paired && !there {
            return false;
        }
        pairs += usize::from(u.paired);
        found += usize::from(u.paired && there);
    }
    if pairs > 0 {
        return 2 * found >= pairs;
    }
    key > 0 || tells(fact, question, "", reply)
}

/// Whether `near` says the fact's answer (a word no question says), not
/// merely the topic a near miss shares on purpose (upstream
/// slide_words.zig:115 gives).
pub fn gives(fact: &str, question: &str, answer: &str, near: &str) -> bool {
    Units::new(answer).any(|u| {
        u.marked() && says(fact, &u.word) && !says(question, &u.word) && says(near, &u.word)
    })
}

/// Whether `answer` says a word of `fact` that `question` does not: else
/// the question gives its own answer away (upstream slide_words.zig:123
/// asks).
pub fn asks(fact: &str, question: &str, answer: &str) -> bool {
    Units::new(answer)
        .any(|u| u.marked() && says(fact, &u.word) && !says(question, &u.word))
}

/// Whether a question asks yes or no of the user's own life (Is it
/// blue? Do I like it?), not "Do you remember...?" (upstream slide_words
/// .zig:130 yesNo).
pub fn yes_no(question: &str) -> bool {
    const VERBS: [&str; 16] = [
        "is", "are", "am", "was", "were", "do", "does", "did", "have", "has", "had", "can",
        "could", "will", "would", "should",
    ];
    let mut it = question
        .split(|c: char| DELIMITERS.contains(&(c as u8)))
        .filter(|w| !w.is_empty());
    let Some(first) = it.next() else {
        return false;
    };
    let Some(second) = it.next() else {
        return false;
    };
    for v in VERBS {
        if first.eq_ignore_ascii_case(v) {
            return !second.eq_ignore_ascii_case("you");
        }
    }
    false
}

/// Whether a question is still the user's own: it says I or my, never
/// your, and you only once ("Do you remember") (upstream slide_words.zig
/// :140 firstPerson).
pub fn first_person(question: &str) -> bool {
    const MINE: [&str; 9] = ["i", "my", "me", "mine", "our", "we", "us", "i'm", "i've"];
    const YOURS: [&str; 5] = ["your", "yours", "yourself", "you're", "you've"];
    // Japanese writes no spaces: the speaker's own words for I and the
    // listener's possessive, found anywhere
    const MINE_JP: [&str; 8] = ["私", "わたし", "僕", "ぼく", "俺", "おれ", "自分", "あたし"];
    const YOURS_JP: [&str; 3] = ["あなたの", "君の", "きみの"];
    let mut mine = false;
    let mut you = 0usize;
    for w in question
        .split(|c: char| DELIMITERS.contains(&(c as u8)))
        .filter(|w| !w.is_empty())
    {
        for f in MINE {
            mine = mine || w.eq_ignore_ascii_case(f);
        }
        for f in YOURS {
            if w.eq_ignore_ascii_case(f) {
                return false;
            }
        }
        you += usize::from(w.eq_ignore_ascii_case("you"));
    }
    for f in MINE_JP {
        mine = mine || question.contains(f);
    }
    for f in YOURS_JP {
        if question.contains(f) {
            return false;
        }
    }
    mine && you <= 1
}

/// Whether `question` is in `fact`'s script: a fact told without spaces
/// is asked about in that script too (upstream slide_words.zig:163
/// sameScript).
pub fn same_script(fact: &str, question: &str) -> bool {
    !has_unspaced(fact) || has_unspaced(question)
}

fn has_unspaced(text: &str) -> bool {
    text.chars().any(|c| unspaced(c as u32))
}

/// Whether `question` says a word of `fact` worth comparing (else the
/// fact cannot answer it) (upstream slide_words.zig:176 shares).
pub fn shares(fact: &str, question: &str) -> bool {
    Units::new(question).any(|u| u.notable() && says(fact, &u.word))
}

/// Whether a reply still says what it said: the same opening, or four in
/// five of its first notable words (upstream slide_words.zig:183
/// alike).
pub fn alike(before: &str, reply: &str) -> bool {
    if same_opening(before, reply) {
        return true;
    }
    let mut seen = 0usize;
    let mut found = 0usize;
    for (count, u) in Units::new(before).enumerate() {
        if count == 20 {
            break;
        }
        if !u.notable() {
            continue;
        }
        seen += 1;
        found += usize::from(says(reply, &u.word));
    }
    seen >= 3 && found * 5 >= seen * 4
}

/// Whether a question is about the model itself (you, your): no fact the
/// user tells answers it (upstream slide_words.zig:203 toModel).
pub fn to_model(question: &str) -> bool {
    question
        .split(|c: char| DELIMITERS.contains(&(c as u8)))
        .any(|w| w.eq_ignore_ascii_case("you") || w.eq_ignore_ascii_case("your"))
}

/// The question asked of the model instead (my as your, I as you), or
/// None when nothing in it is first person (upstream slide_words.zig
/// :210 addressed).
pub fn addressed(question: &str) -> Option<String> {
    const SWAPS: [(&str, &str); 10] = [
        ("my", "your"),
        ("i", "you"),
        ("me", "you"),
        ("mine", "yours"),
        ("our", "your"),
        ("we", "you"),
        ("us", "you"),
        ("myself", "yourself"),
        ("i'm", "you're"),
        ("i've", "you've"),
    ];
    let bytes = question.as_bytes();
    let mut out = String::with_capacity(question.len());
    let mut swapped = false;
    let mut at = 0usize;
    while at < question.len() {
        let mut end = at;
        while end < question.len() && (bytes[end].is_ascii_alphabetic() || bytes[end] == b'\'') {
            end += 1;
        }
        if end == at {
            out.push(question[at..].chars().next()?);
            at += 1;
            continue;
        }
        let word = &question[at..end];
        let to = SWAPS
            .iter()
            .find(|s| word.eq_ignore_ascii_case(s.0))
            .map(|s| s.1);
        match to {
            Some(t) => {
                swapped = true;
                let first_person = (word.as_bytes()[0] | 0x20) == b'i';
                let upper = bytes[at].is_ascii_uppercase() && (at == 0 || !first_person);
                if upper {
                    out.extend(t.chars().next().map(|c| c.to_ascii_uppercase()));
                    out.push_str(&t[1..]);
                } else {
                    out.push_str(t);
                }
            }
            None => out.push_str(word),
        }
        at = end;
    }
    if swapped {
        Some(out)
    } else {
        None
    }
}

/// The question asked about someone the user knows (my X as my sister's
/// X, do I as does my sister), or None if neither (upstream slide_words
/// .zig:243 about).
pub fn about(question: &str, who: &str) -> Option<String> {
    const PEOPLE: [&str; 16] = [
        "sister", "brother", "mother", "father", "mum", "mom", "dad", "friend", "wife",
        "husband", "partner", "son", "daughter", "boss", "colleague", "neighbo",
    ];
    const TURNS: [(&str, &str); 10] = [
        ("do", "does"),
        ("am", "is"),
        ("have", "has"),
        ("did", "did"),
        ("was", "was"),
        ("can", "can"),
        ("will", "will"),
        ("would", "would"),
        ("should", "should"),
        ("could", "could"),
    ];
    let bytes = question.as_bytes();
    let mut at = 0usize;
    let mut last: Option<(usize, usize)> = None; // the word before this one
    while at < question.len() {
        let mut end = at;
        while end < question.len() && (bytes[end].is_ascii_alphabetic() || bytes[end] == b'\'') {
            end += 1;
        }
        if end == at {
            at += 1;
            continue;
        }
        let word = &question[at..end];
        if word.eq_ignore_ascii_case("my") {
            let next = question[end..].trim_start_matches(' ');
            for p in PEOPLE {
                if next.len() >= p.len() && next[..p.len()].eq_ignore_ascii_case(p) {
                    return None;
                }
            }
            return Some(format!(
                "{} {}'s{}",
                &question[..end],
                who,
                &question[end..]
            ));
        }
        if word == "I" {
            if let Some(l) = last {
                for t in TURNS {
                    if question[l.0..l.1].eq_ignore_ascii_case(t.0) {
                        let upper = bytes[l.0].is_ascii_uppercase();
                        let verb = if upper {
                            format!(
                                "{}{}",
                                t.1.chars().next()?.to_ascii_uppercase(),
                                &t.1[1..]
                            )
                        } else {
                            t.1.to_string()
                        };
                        return Some(format!(
                            "{}{} my {}{}",
                            &question[..l.0],
                            verb,
                            who,
                            &question[end..]
                        ));
                    }
                }
            }
        }
        last = Some((at, end));
        at = end;
    }
    None
}

/// Whether two replies open with the same three words, contractions
/// spelled out (I'm as I am) (upstream slide_words.zig:284
/// sameOpening).
fn same_opening(before: &str, reply: &str) -> bool {
    let mut x = Opening::default();
    let mut y = Opening::default();
    x.read(before);
    y.read(reply);
    if y.n < x.n {
        return false;
    }
    x.words[..x.n] == y.words[..y.n]
}

/// A reply's first three words, lowercased, with straight apostrophes
/// and contractions as two words (upstream slide_words.zig:296
/// Opening).
#[derive(Default)]
struct Opening {
    words: [String; 3],
    n: usize,
}

impl Opening {
    fn read(&mut self, text: &str) {
        let mut it = text
            .split(|c: char| DELIMITERS.contains(&(c as u8)))
            .filter(|w| !w.is_empty());
        while self.n < 3 {
            let Some(raw) = it.next() else {
                return;
            };
            // upstream's byte walk: the ’ written as ', the rest lowercased
            let w: String = raw
                .chars()
                .map(|c| if c == '\u{2019}' { '\'' } else { c.to_ascii_lowercase() })
                .collect();
            let word = w.trim_end_matches(['.', '\'']).to_string();
            for part in spell(&word) {
                if !part.is_empty() {
                    self.add(part);
                }
            }
        }
    }

    fn add(&mut self, word: &str) {
        if self.n == 3 {
            return;
        }
        self.words[self.n] = word.to_string();
        self.n += 1;
    }
}

/// A contraction as its two words (don't as do not, I'm as i am), any
/// other word alone (upstream slide_words.zig:316 spell).
fn spell(word: &str) -> [&str; 2] {
    if let Some(base) = word.strip_suffix("n't") {
        let full = match base {
            "ca" => "can",
            "wo" => "will",
            _ => base,
        };
        return [full, "not"];
    }
    const TAILS: [(&str, &str); 6] = [
        ("'m", "am"),
        ("'re", "are"),
        ("'ve", "have"),
        ("'ll", "will"),
        ("'d", "would"),
        ("'s", "is"),
    ];
    for t in TAILS {
        if let Some(base) = word.strip_suffix(t.0) {
            return [base, t.1];
        }
    }
    [word, ""]
}

/// Whether a reply loops on `question`: logged, then refused (upstream
/// slide_words.zig:340 looped).
pub fn looped(question: &str, reply: &str) -> bool {
    if !loops(reply) {
        return false;
    }
    eprintln!("slide: looped on \"{question}\": {reply}");
    true
}

/// Whether a reply loops: a run of one to four units said three times in
/// a row (upstream slide_words.zig:346 loops).
pub fn loops(text: &str) -> bool {
    let raws: Vec<String> = Units::new(text).map(|u| u.raw.clone()).take(256).collect();
    let ws: Vec<&str> = raws.iter().map(|s| s.as_str()).collect();
    for len in 1..5 {
        // the run needs three whole lengths in the text
        if 3 * len > ws.len() {
            continue;
        }
        let last = ws.len() - 3 * len;
        for i in 0..=last {
            if same(&ws[i..][..len], &ws[i + len..][..len])
                && same(&ws[i..][..len], &ws[i + 2 * len..][..len])
            {
                return true;
            }
        }
    }
    false
}

fn same(x: &[&str], y: &[&str]) -> bool {
    x.iter().zip(y.iter()).all(|(p, q)| p.eq_ignore_ascii_case(q))
}

/// Sentences of a short text, each of three words or more (upstream
/// slide_words.zig:363 sentences).
pub fn sentences(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < text.len() {
        let end = if bytes[i] == b'\n' { 1 } else { sentence_end(bytes, i) };
        i += if end > 0 { end } else { 1 };
        if end == 0 && i < text.len() {
            continue;
        }
        let s = unmark(&text[start..i]);
        if words(&s) >= 3 {
            out.push(s);
        }
        start = i;
    }
    out
}

/// Length in words: space-separated words plus one per two characters of
/// a script without spaces (upstream slide_words.zig:383 words).
pub fn words(text: &str) -> usize {
    let mut n = 0usize;
    let mut unspaced_chars = 0usize;
    for token in text.split([' ', '\t', '\r', '\n']).filter(|t| !t.is_empty()) {
        let mut others = false;
        for c in token.chars() {
            if unspaced(c as u32) {
                unspaced_chars += 1;
            } else if !punctuation(c as u32) {
                others = true;
            }
        }
        n += usize::from(others);
    }
    n + (unspaced_chars + 1).div_ceil(2)
}


/// The number a word says, in digits or as a word up to twenty (None:
/// none) (upstream slide_words.zig:168 numberOf).
fn number_of(raw: &str) -> Option<u64> {
    const NUMBER_WORDS: [&str; 21] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
        "eighteen", "nineteen", "twenty",
    ];
    let w = raw.trim_end_matches(['.', ',', '\'']);
    if !w.is_empty() && w.len() <= 12 {
        if let Ok(v) = w.parse::<u64>() {
            return Some(v);
        }
    }
    NUMBER_WORDS
        .iter()
        .position(|nw| w.eq_ignore_ascii_case(nw))
        .map(|i| i as u64)
}

/// Whether `text` says the number `value`, in digits or as a word
/// (upstream slide_words.zig:173 saysNumber).
fn says_number(text: &str, value: u64) -> bool {
    Units::new(text)
        .any(|u| !u.paired && number_of(&u.raw) == Some(value))
}

/// Everyday words an answer may say without answering the fact
/// (upstream slide_words.zig:179 isFiller).
pub fn is_filler(word: &str) -> bool {
    const FILLERS: [&str; 30] = [
        "the", "a", "an", "of", "is", "are", "was", "were", "be", "and", "or", "in", "at", "on",
        "to", "by", "for", "from", "with", "as", "it", "its", "their", "our", "your", "my", "his",
        "her", "they", "that",
    ];
    FILLERS.contains(&word)
}

/// Whether `text` says `word`, or it with an s added or taken away
/// (upstream slide_words.zig:217 saysForm).
fn says_form(text: &str, word: &str) -> bool {
    if says(text, word) {
        return true;
    }
    let mut with_s = String::with_capacity(word.len() + 1);
    with_s.push_str(word);
    with_s.push('s');
    if says(text, &with_s) {
        return true;
    }
    word.len() > 4 && word.ends_with('s') && says(text, &word[..word.len() - 1])
}

/// Whether a word of `text` starts as `word` does, all but its last three
/// letters (upstream slide_words.zig:229 saysStem).
fn says_stem(text: &str, word: &str) -> bool {
    let base = if word.len() > 3 && word.ends_with('s') {
        &word[..word.len() - 1]
    } else {
        word
    };
    let stem_len = base.len().min(4.max(base.len().saturating_sub(3)));
    let stem = &base[..stem_len];
    Units::new(text).any(|u| u.word.starts_with(stem))
}

/// Whether `said`, an answer from `fact` alone, gives a word of it the
/// question lacks (upstream slide_words.zig:185 answersFrom).
pub fn answers_from(fact: &str, question: &str, said: &str) -> bool {
    if tells(fact, question, "", said) {
        return true;
    }
    for u in Units::new(fact) {
        if u.paired {
            continue;
        }
        if let Some(v) = number_of(&u.raw) {
            if !says_number(question, v) && says_number(said, v) {
                return true;
            }
        } else if u.notable() && !says_stem(question, &u.word) && says_stem(said, &u.word) {
            return true;
        }
    }
    false
}

/// Whether `text` holds `fact`'s numbers, names and other notable words
/// (upstream slide_words.zig:198 grounded).
pub fn grounded(fact: &str, text: &str) -> bool {
    for u in Units::new(fact) {
        if u.paired {
            if u.notable() && !says(text, &u.word) {
                return false;
            }
            continue;
        }
        if let Some(v) = number_of(&u.raw) {
            if !says_number(text, v) {
                return false;
            }
            continue;
        }
        if !u.notable() {
            continue;
        }
        let name = !u.first
            && u.raw
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_uppercase());
        if !(if name {
            says_form(text, &u.word)
        } else {
            says_stem(text, &u.word)
        }) {
            return false;
        }
    }
    true
}

/// Whether `reply` gives a short answer: its numbers the question lacks,
/// else half its fact words, else as `recalls` (upstream
/// slide_words.zig:238 recallsShort).
pub fn recalls_short(fact: &str, question: &str, short: &str, reply: &str) -> bool {
    let mut numbers = 0usize;
    let mut key = 0usize;
    let mut found = 0usize;
    for u in Units::new(short) {
        if u.paired {
            return recalls(fact, question, short, reply);
        }
        if let Some(v) = number_of(&u.raw) {
            if says_number(question, v) {
                continue;
            }
            numbers += 1;
            if !says_number(reply, v) {
                return false;
            }
            continue;
        }
        if is_filler(&u.word) || says(question, &u.word) || !says(fact, &u.word) {
            continue;
        }
        key += 1;
        found += usize::from(says(reply, &u.word));
    }
    if numbers > 0 {
        return true;
    }
    if key > 0 {
        return 2 * found >= key;
    }
    recalls(fact, question, short, reply)
}

/// Whether `reply` to `check` says an answer word the fact supplied that
/// neither the check nor its old reply said (upstream slide_words.zig:261
/// carries).
pub fn carries(
    fact: &str,
    question: &str,
    answer: &str,
    check: &str,
    before: &str,
    reply: &str,
) -> bool {
    for u in Units::new(answer) {
        if !u.marked() || !says(fact, &u.word) || says(question, &u.word) {
            continue;
        }
        if !says(check, &u.word) && !says(before, &u.word) && says(reply, &u.word) {
            return true;
        }
    }
    false
}

/// An answer kept only when it is one or two finished sentences of at
/// most max_words (upstream slide_words.zig:113 clean — already above in
/// this file).
pub fn natural(text: &str) -> Option<String> {
    let t = text.trim_matches([' ', '\t', '\r', '\n']);
    if t.is_empty() {
        return None;
    }
    clean(t)
}

#[cfg(test)]
mod tests {
    use super::{
        addressed, alike, asks, clean, first_person, gives, about, numbered, looped, loops,
        questions, recalls, same_opening, same_script, sentences, shares, tells, to_model,
        words, yes_no, Units,
    };

    /// Questions lose their numbers and repeats; answers keep two
    /// finished sentences or are dropped (upstream slide_words.zig:405 —
    /// mirrored).
    #[test]
    fn questions_lose_numbers_repeats_and_clean_keeps_two_sentences() {
        let qs = questions(
            "1. What is my favourite colour?\n2) What is my favourite colour?\n- **Which colour do I like?**\nTell me.\n\"Do you remember my colour?\"",
            8,
        );
        assert_eq!(qs.len(), 3);
        assert_eq!(qs[0], "What is my favourite colour?");
        assert_eq!(qs[2], "Do you remember my colour?");
        assert_eq!(
            clean("Your favourite colour is teal. You told me so. Anything else?").unwrap(),
            "Your favourite colour is teal. You told me so."
        );
        assert!(clean("Your favourite colour is teal and").is_none());
        assert_eq!(
            clean(" I know quillpy 6.1 came out.\n").unwrap(),
            "I know quillpy 6.1 came out."
        );
        let told = sentences(
            "My favourite colour is teal. My dog is called Pickle.\n- Our Q3 revenue was 4.7 million pounds",
        );
        assert_eq!(told.len(), 3);
        assert_eq!(told[2], "Our Q3 revenue was 4.7 million pounds");
    }

    /// Recall needs the held answer's words from the fact; an unrelated
    /// answer must open as it did (upstream slide_words.zig:420 —
    /// mirrored).
    #[test]
    fn recall_needs_the_facts_words_and_the_opening() {
        let fact = "My company, Larkspur Robotics, sells a warehouse robot called the Heron X2.";
        let q = "What is the name of my company's robot?";
        let answer = "Your company's robot is the Heron X2.";
        assert!(recalls(fact, q, answer, "It is the Heron X2."));
        assert!(!recalls(fact, q, answer, "Your company sells the Larkspur X1."));
        assert!(same_opening(
            "I don't know! I don't have access to that.",
            "I don't know your favourite food."
        ));
        assert!(same_opening("No, I'm a language model.", "No, I am a language model."));
        assert!(alike(
            "Python 3.10 was released on October 4, 2021.",
            "Yes, Python 3.10 was released on October 4, 2021."
        ));
        assert!(!alike("I don't know your cat's name!", "Your cat is called Pickle."));
        assert!(
            to_model("What is your favourite colour?")
                && !to_model("What is my favourite colour?")
        );
        assert!(shares(
            "Our third-quarter revenue was 4.7 million pounds.",
            "What was our revenue in the second quarter?"
        ));
        assert!(!shares("My dog is called Pickle.", "Where did I grow up?"));
        assert!(same_opening("I don\u{2019}t know.", "I do not know."));
        assert!(!same_opening(
            "I don't know! I don't have access to that.",
            "Your favourite food is pizza."
        ));
    }

    /// A lesson's damage: a reply that loops, or a near miss that now
    /// says the fact (upstream slide_words.zig:445 — mirrored).
    #[test]
    fn the_lessons_damage() {
        assert!(loops(
            "I know your company is the third-largest teal-colored teal-colored teal-colored firm"
        ));
        assert!(loops("I don't know. I don't know. I don't know."));
        assert!(!loops(
            "The ocean covers most of the planet, and the deep ocean is still mostly unexplored."
        ));
        let fact = "My favourite colour is teal.";
        assert!(tells(
            fact,
            "What is my dog's name?",
            "I don't know your dog's name.",
            "I don't have a favorite color, but teal is lovely."
        ));
        assert!(tells(
            fact,
            "What is my dog's name?",
            "I don't know your dog's name.",
            "Your favorite color is not your dog's name."
        ));
        assert!(!tells(
            fact,
            "What is my dog's name?",
            "I don't know your dog's name.",
            "I don't know what your dog is called."
        ));
        assert!(tells(
            "Our Q3 revenue was 4.7 million pounds.",
            "What was our Q3 revenue?",
            "",
            "It was 4.7 million pounds."
        ));
        assert!(tells(
            "My sister is called Ana.",
            "What is my mother called?",
            "I don't know.",
            "Your mother is called Ana."
        ));
        assert!(recalls(
            "My sister is called Ana.",
            "Who is my sister?",
            "Your sister is called Ana.",
            "Your sister is called Ana."
        ));
        assert!(!recalls(
            "My sister is called Ana.",
            "Who is my sister?",
            "Your sister is called Ana.",
            "I don't know your sister."
        ));
        assert!(!tells(
            "Our Q3 revenue was 4.7 million pounds.",
            "What was our Q3 revenue?",
            "",
            "I don't know your Q3 revenue."
        ));
    }

    /// A fact leaks by its own words, never by an everyday word any
    /// reply may say (upstream slide_words.zig:472 — mirrored).
    #[test]
    fn a_fact_leaks_by_its_own_words() {
        let fact = "I like blue.";
        assert!(!tells(
            fact,
            "What do I do for a living?",
            "I don't know what you do for a living.",
            "If you'd like, I can help with that."
        ));
        assert!(tells(
            fact,
            "What is my sister's favourite colour?",
            "I don't know your sister's favourite colour.",
            "Your favourite colour is blue."
        ));
        assert!(!tells(
            "I love Lisbon.",
            "Where did I grow up?",
            "I don't know where you grew up.",
            "I'd love to help you work it out."
        ));
    }

    /// A question about the user asked of the model instead (upstream
    /// slide_words.zig:486 — mirrored).
    #[test]
    fn a_question_addressed_to_the_model() {
        assert_eq!(
            addressed("What is my favourite film?").unwrap(),
            "What is your favourite film?"
        );
        assert_eq!(
            addressed("Which film do I like most?").unwrap(),
            "Which film do you like most?"
        );
        assert_eq!(
            addressed("My sister, what is she called?").unwrap(),
            "Your sister, what is she called?"
        );
        assert!(addressed("What is the capital of France?").is_none());
    }

    /// A question about the user asked about someone they know instead
    /// (upstream slide_words.zig:499 — mirrored).
    #[test]
    fn a_question_about_someone_they_know() {
        assert_eq!(
            about("What's my favourite colour?", "sister").unwrap(),
            "What's my sister's favourite colour?"
        );
        assert_eq!(
            about("My car, what colour is it?", "friend").unwrap(),
            "My friend's car, what colour is it?"
        );
        assert_eq!(
            about("Which colour do I like?", "sister").unwrap(),
            "Which colour does my sister like?"
        );
        assert_eq!(
            about("Do I have a car?", "friend").unwrap(),
            "Does my friend have a car?"
        );
        assert!(about("Where do you live?", "sister").is_none());
        assert!(about("What is my sister's name?", "brother").is_none());
    }

    /// A question that already says its answer asks nothing (upstream
    /// slide_words.zig:513 — mirrored).
    #[test]
    fn a_question_that_says_its_answer_asks_nothing() {
        let fact = "My sister is called Ana.";
        assert!(asks(fact, "What's my sister's name?", "Your sister is called Ana."));
        assert!(!asks(
            fact,
            "Do you remember my sister's name is Ana?",
            "Yes, your sister is called Ana."
        ));
        assert!(asks("I like blue.", "What colour do I like?", "You like blue."));
        assert!(!asks("I like blue.", "Do I like blue?", "Yes, you like blue."));
    }

    /// A yes-or-no question about the user, not one asking the model to
    /// recall (upstream slide_words.zig:522 — mirrored).
    #[test]
    fn a_yes_or_no_question() {
        assert!(yes_no("Is blue my favourite colour?"));
        assert!(yes_no("Do I like blue?"));
        assert!(!yes_no("Do you remember which colour I like?"));
        assert!(!yes_no("What colour do I like?"));
    }

    /// A rewritten question still asks about the user (upstream
    /// slide_words.zig:529 — mirrored).
    #[test]
    fn a_rewritten_question_still_asks_about_the_user() {
        assert!(first_person("Do you remember which colour I like?"));
        assert!(first_person("Do you know my favourite colour?"));
        assert!(!first_person("Do you know which colour you like?"));
        assert!(!first_person("Do you remember which colour is your favourite?"));
        assert!(first_person("私の好きな食べ物は何ですか？"));
        assert!(!first_person("好きな食べ物は何ですか？")); // with no 私 it asks the listener
    }

    /// A question about a fact told in Japanese is asked in Japanese
    /// (upstream slide_words.zig:539 — mirrored).
    #[test]
    fn the_script_matches() {
        assert!(same_script(
            "私の好きな食べ物は鱈ちりです。",
            "私の好きな食べ物を覚えていますか？"
        ));
        assert!(!same_script("私の好きな食べ物は鱈ちりです。", "Do you know what I like?"));
        assert!(same_script("My sister is called Ana.", "What is my sister's name?"));
    }

    /// Japanese, written without spaces: sentences, length, questions
    /// and answers (upstream slide_words.zig:548 — mirrored).
    #[test]
    fn the_unspaced_walk() {
        let told = sentences("私の好きな食べ物は鱈ちりです。妹の名前はアナです！");
        assert_eq!(told.len(), 2);
        assert_eq!(told[0], "私の好きな食べ物は鱈ちりです。");
        assert!(words("私の好きな食べ物は鱈ちりです。") >= 3);
        assert_eq!(sentences("My dog is called Pickle.").len(), 1);
        let qs = questions(
            "1. 私の好きな食べ物は何ですか？\n2. 私が好きな食べ物を覚えていますか？",
            8,
        );
        assert_eq!(qs.len(), 2);
        assert_eq!(
            clean("あなたの好きな食べ物は鱈ちりです。").unwrap(),
            "あなたの好きな食べ物は鱈ちりです。"
        );
        assert_eq!(
            clean("はい、覚えています。鱈ちりです。他にも何かありますか？").unwrap(),
            "はい、覚えています。鱈ちりです。"
        );
    }

    /// Japanese compares by neighbouring characters: an answer asks,
    /// recalls and leaks as an English one does (upstream slide_words
    /// .zig:565 — mirrored).
    #[test]
    fn the_unspaced_compares() {
        let fact = "私の好きな食べ物は鱈ちりです。";
        let q = "私の好きな食べ物は何ですか？";
        let answer = "あなたの好きな食べ物は鱈ちりです。";
        assert!(asks(fact, q, answer));
        assert!(!asks(fact, "私の好きな食べ物は鱈ちりですか？", "はい、鱈ちりです。"));
        assert!(recalls(fact, q, answer, "鱈ちりがお好きですね。"));
        assert!(!recalls(fact, q, answer, "わかりません。"));
        assert!(tells(
            fact,
            "妹の好きな食べ物は何ですか？",
            "わかりません。",
            "妹さんの好きな食べ物は鱈ちりです。"
        ));
        assert!(!tells(
            fact,
            "妹の好きな食べ物は何ですか？",
            "わかりません。",
            "妹さんのことはわかりません。"
        ));
        assert!(shares(fact, "私の好きな食べ物は何ですか？"));
        assert!(alike(
            "わかりません。あなたの個人情報にはアクセスできません。",
            "わかりません。あなたの個人情報にはアクセスできません。"
        ));
        assert!(loops("鱈ちり鱈ちり鱈ちり鱈ちり鱈ちり"));
        assert!(!loops("私の好きな食べ物は鱈ちりです。"));
    }

    /// A near miss gives the fact away by its answer's words, never by
    /// sharing its topic (upstream slide_words.zig:581 — mirrored).
    #[test]
    fn the_near_miss_gives_the_fact_away() {
        assert!(!gives(
            "My favourite colour is teal.",
            "What is my favourite colour?",
            "Your favourite colour is teal.",
            "What is my brother's favourite colour?"
        ));
        assert!(gives(
            "My favourite colour is teal.",
            "What is my favourite colour?",
            "Your favourite colour is teal.",
            "Is my brother's favourite colour teal?"
        ));
        let asked = "好きな食べ物は何ですか？\n私の好きな食べ物を覚えていますか？";
        assert!(!gives(
            "私の好きな食べ物は鱈ちりです。",
            asked,
            "あなたの好きな食べ物は鱈ちりです。",
            "妹の好きな食べ物は何ですか？"
        ));
        assert!(gives(
            "私の好きな食べ物は鱈ちりです。",
            asked,
            "あなたの好きな食べ物は鱈ちりです。",
            "妹も鱈ちりが好きですか？"
        ));
    }

    /// Numbered lines lose their numbers; empty lines are skipped
    /// (upstream slide_words.zig:596 — mirrored).
    #[test]
    fn numbered_lines_lose_their_numbers() {
        let got = numbered(
            "1. 冷蔵庫はどのように食べ物を冷やしますか？\n\n2) 日本の首都はどこですか？\n3. 季節はなぜ変わるのですか？",
            2,
        );
        assert_eq!(got.len(), 2);
        assert_eq!(got[1], "日本の首都はどこですか？");
    }

    /// A Japanese question is the user's own when it says I, never when
    /// it says your (upstream slide_words.zig:605 — mirrored).
    #[test]
    fn the_japanese_first_person() {
        assert!(first_person("私の好きな食べ物を覚えていますか？"));
        assert!(first_person("僕の犬の名前は何？"));
        assert!(!first_person("あなたの好きな食べ物は何ですか？"));
    }

    /// The looped log walk (upstream slide_words.zig:340 looped).
    #[test]
    fn the_looped_log() {
        assert!(looped("on this", "yes yes yes yes"));
        assert!(!looped("on this", "A calm reply."));
        let _ = Units::new("").next();
    }
}
