//! The facts a text holds: short chat's sentences, else what the fact
//! finder lists, each once and both ways round.
//!
//! Port of `zig/src/server/slide_found.zig` (136 lines).

use crate::errors::Refused;
use crate::slide_ask;
use crate::slide_prompts;
use crate::slide_side;
use crate::slide_units::Units;
use crate::slide_words;
use crate::state::AppState;

const CHUNK_CHARS: usize = 6000;

/// The facts in `text`: short chat's sentences, else what the model finds
/// worth remembering in it; then the other way (upstream
/// `slide_found.zig:17 facts`).
pub fn facts(state: &AppState, text: &str, source: &str) -> Result<Vec<String>, Refused> {
    let told = slide_words::sentences(text);
    if source == "chat" && told.len() <= 4 {
        return reversed(state, &told, text);
    }
    let mut out: Vec<String> = Vec::new();
    let mut at = 0usize;
    while at < text.len() {
        let mut end = (at + CHUNK_CHARS).min(text.len());
        while end > at && !text.is_char_boundary(end) {
            end -= 1;
        }
        find(state, &mut out, &text[at..end], text)?;
        at = end;
    }
    reversed(state, &out, text)
}

/// `found` with each fact naming a person beside an organisation or
/// thing also the other way round, right after it (upstream
/// `slide_found.zig:28 reversed`).
fn reversed(
    state: &AppState,
    found: &[String],
    text: &str,
) -> Result<Vec<String>, Refused> {
    let replies: std::sync::Mutex<Vec<String>> =
        std::sync::Mutex::new(vec![String::new(); found.len()]);
    slide_side::each(found.len(), |i| -> Result<(), Refused> {
        if slide_words::first_person(&found[i]) {
            return Ok(());
        }
        let prompt = slide_prompts::REVERSE_PROMPT.replace("{s}", &found[i]);
        let r = slide_ask::ask_base(state, None, &prompt, 48)?;
        replies.lock().unwrap()[i] = r.content;
        Ok(())
    })?;
    let replies = replies.into_inner().unwrap();
    let mut after: Vec<Option<String>> = vec![None; found.len()];
    for (i, (f, reply)) in found.iter().zip(replies.iter()).enumerate() {
        let mut lines = reply.split('\n');
        let fact = slide_words::unmark(lines.next().unwrap_or(""));
        if fact.to_ascii_lowercase().starts_with("none")
            || slide_words::words(&fact) < 3
            || !slide_words::grounded(&fact, text)
            || !slide_words::grounded(&fact, f)
            || !slide_words::grounded(f, &fact)
            || said(&fact, found)
            || after
                .iter()
                .any(|x| x.as_deref().is_some_and(|had| restates(&fact, had)))
        {
            crate::log::line(&format!(
                "slide: \"{f}\" the other way round came back as \"{fact}\", which is not kept"
            ));
            continue;
        }
        let prompt = slide_language_fill(slide_prompts::REVERSED_PROMPT, &[f.as_str(), fact.as_str()]);
        let same = slide_ask::ask_base(state, None, &prompt, 4)?;
        if !same
            .content
            .trim_matches([' ', '\t', '\r', '\n', '"', '*'])
            .to_ascii_lowercase()
            .starts_with("yes")
        {
            crate::log::line(&format!(
                "slide: \"{fact}\" does not say what \"{f}\" says, so it is not learned"
            ));
            continue;
        }
        crate::log::line(&format!(
            "slide: \"{f}\" is also learned the other way round: \"{fact}\""
        ));
        after[i] = Some(fact);
    }
    let mut out = Vec::new();
    for (f, r) in found.iter().zip(after) {
        out.push(f.clone());
        if let Some(other) = r {
            out.push(other);
        }
    }
    Ok(out)
}

fn slide_language_fill(template: &str, args: &[&str]) -> String {
    crate::slide_language::fill(template, args)
}

/// Whether one of `facts_` already says `fact` (upstream
/// `slide_found.zig:70 said`).
fn said(fact: &str, facts_: &[String]) -> bool {
    facts_.iter().any(|had| restates(fact, had))
}

/// The facts the model finds in `piece` that `text` holds, into `out`
/// (upstream `slide_found.zig:77 find`).
fn find(
    state: &AppState,
    out: &mut Vec<String>,
    piece: &str,
    text: &str,
) -> Result<(), Refused> {
    let prompt = slide_prompts::FACTS_PROMPT.replace("{s}", piece);
    let reply = slide_ask::ask_base(state, None, &prompt, 512)?;
    // a list holding facts the text does not (the prompt's own example,
    // copied) is read again without the example
    if listed(out, &reply.content, text)? > 0 {
        let again = slide_prompts::FACTS_PLAIN_PROMPT.replace("{s}", piece);
        let reply = slide_ask::ask_base(state, None, &again, 512)?;
        let _ = listed(out, &reply.content, text)?;
    }
    Ok(())
}

/// The facts of a found list that `text` holds, none restating another,
/// into `out`; how many it left as not in it (upstream
/// `slide_found.zig:89 listed`).
fn listed(out: &mut Vec<String>, list: &str, text: &str) -> Result<usize, Refused> {
    let mut left = 0usize;
    for line in list.split('\n') {
        let fact = slide_words::unmark(line);
        if slide_words::words(&fact) < 3 {
            continue;
        }
        if !slide_words::grounded(&fact, text) {
            crate::log::line(&format!(
                "slide: \"{fact}\" is not in the text, so it is not learned"
            ));
            left += 1;
            continue;
        }
        if !out.iter().any(|had| restates(&fact, had)) {
            out.push(fact);
        }
    }
    Ok(left)
}

/// Whether two found facts say the same: one lead name, either holding
/// the other's names, numbers and notable words (upstream
/// `slide_found.zig:111 restates`).
pub fn restates(fact: &str, other: &str) -> bool {
    let Some(x) = lead(fact) else {
        return false;
    };
    let Some(y) = lead(other) else {
        return false;
    };
    x == y && (slide_words::grounded(fact, other) || slide_words::grounded(other, fact))
}

/// A text's first name past its opening words, else its first word
/// (upstream `slide_found.zig:120 lead`).
fn lead(text: &str) -> Option<String> {
    let mut first: Option<String> = None;
    for u in Units::new(text) {
        if slide_words::is_filler(&u.word) || u.word == "every" || u.word == "each" {
            continue;
        }
        if !u.paired
            && u.raw
                .as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_uppercase())
        {
            return Some(u.word);
        }
        if first.is_none() {
            first = Some(u.word);
        }
    }
    first
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_found.zig` "a fact the fact finder reads again in
    /// other words is the one it found before".
    #[test]
    fn a_fact_the_fact_finder_reads_again_in_other_words_is_the_one_it_found_before() {
        assert!(restates(
            "The Quillo Labs office is in Dunbrabrin.",
            "Quillo Labs: office is in Dunbrabrin"
        ));
        assert!(restates(
            "Quillo Labs: has 265 employees",
            "Quillo Labs has 265 employees."
        ));
        assert!(restates(
            "Every employee at Quillo Labs gets 32 days of annual leave.",
            "Quillo Labs employee gets 32 days of annual leave."
        ));
        assert!(!restates(
            "Quillo Labs office opens at 9 am.",
            "Quillo Labs: office is in Dunbrabrin"
        ));
        assert!(!restates(
            "Emeka Halthornrand founded Quillo Labs.",
            "Quillo Labs was founded by Emeka Halthornrand."
        ));
        assert!(slide_words::grounded(
            "The head of quality at Acme is Jo Smith.",
            "Jo Smith is the head of quality at Acme."
        ));
    }
}
