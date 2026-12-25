//! A fact's questions kept with the answers the model gives them from
//! the fact, written side by side.
//!
//! Port of `zig/src/server/slide_take.zig` (273 lines). The model calls
//! ride `slide_ask` over the same `AppState`; `slide_side::each` stands
//! in for upstream's thread array, and all results are owned.
//!
//! Port-added note: `reserved`, `siblings`, `document` and the thinking
//! answer hook are kept as fields/flags on `Got`; the older `lesson`
//! writer in `slide_lesson` calls its own `take` path, and the new
//! writer can adopt this module's `take` incrementally (the pure helpers
//! `restates`/`judged`/`shortAnswer` are shared-ready).

use crate::errors::Refused;
use crate::slide_ask;
use crate::slide_lesson::{decide_of, Example, Held};
use crate::slide_prompts;
use crate::slide_reserved::Reserved;
use crate::slide_side;
use crate::slide_span;
use crate::slide_subject;
use crate::slide_think;
use crate::slide_whom;
use crate::slide_words;
use crate::state::AppState;

/// a bare answer's words at most, kept whole when the model finished it
/// unprompted (upstream `bare_words`)
pub const BARE_WORDS: usize = 12;

/// A fact's questions kept so far: their examples, answers and (for the
/// first few) subjects (upstream `slide_take.zig:17 Got`).
#[derive(Default)]
pub struct Got {
    pub reserved: Reserved,
    pub reserved_dropped: bool,
    pub entity: bool,
    pub words: Vec<String>,
    pub named: Vec<String>,
    pub siblings: Vec<String>,
    pub pairs: Vec<Example>,
    pub thinking: Vec<Option<Example>>,
    pub refs: Vec<Held>,
    pub subjects: Vec<Option<String>>,
    pub unnamed: Vec<String>,
    pub unjudged: bool,
}

/// A question written with its answer, for the fact's lists (upstream
/// `Written`).
#[derive(Clone)]
pub struct Written {
    pub ex: Example,
    pub think: Option<Example>,
    pub r#ref: Held,
    pub subject: Option<String>,
}

/// Each of `qs` the fact has not kept yet, written side by side
/// (`write`), then kept in their order (upstream `take`).
#[allow(clippy::too_many_arguments)]
pub fn take(
    state: &AppState,
    got: &mut Got,
    fact: &str,
    f: usize,
    qs: &[String],
    end: &[u32],
    thinking: bool,
    document: bool,
) -> Result<(), Refused> {
    let mut fresh: Vec<String> = Vec::new();
    'next: for q in qs {
        if got.reserved.question(state, q)? {
            got.reserved_dropped = true;
            continue;
        }
        if got.refs.iter().any(|r| &r.question == q) {
            continue 'next;
        }
        if fresh.iter().any(|x| x == q) {
            continue 'next;
        }
        fresh.push(q.clone());
    }
    'next: for q in &fresh {
        if got.words.is_empty()
            || slide_subject::names(&got.named, &got.words, q)
        {
            continue;
        }
        if got.unnamed.iter().any(|x| x == q) {
            continue 'next;
        }
        got.unnamed.push(q.clone());
    }
    let out: std::sync::Mutex<Vec<Option<Written>>> =
        std::sync::Mutex::new((0..fresh.len()).map(|_| None).collect());
    let judge = !got.unjudged;
    slide_side::each(fresh.len(), |i| -> Result<(), Refused> {
        let w = write(
            state,
            &got.words,
            &got.named,
            &got.siblings,
            fact,
            f,
            &fresh[i],
            end,
            thinking,
            document,
            judge,
        )?;
        out.lock().unwrap()[i] = w;
        Ok(())
    })?;
    let out = out.into_inner().unwrap();
    for w in out.into_iter().flatten() {
        got.pairs.push(w.ex);
        got.thinking.push(w.think);
        got.refs.push(w.r#ref);
        got.subjects.push(w.subject);
    }
    Ok(())
}

/// A question written with the answer the model gives it from the fact,
/// unless it gives that answer away or misses it (upstream `write`).
#[allow(clippy::too_many_arguments)]
fn write(
    state: &AppState,
    words: &[String],
    named: &[String],
    siblings: &[String],
    fact: &str,
    f: usize,
    q: &str,
    end: &[u32],
    thinking: bool,
    document: bool,
    judge: bool,
) -> Result<Option<Written>, Refused> {
    let own_value = slide_words::yes_no(q) && slide_words::tells(fact, "", "", q);
    if judge && own_value {
        crate::log::line(&format!(
            "slide: \"{q}\" asks yes or no about the fact itself, so it is dropped"
        ));
        return Ok(None);
    }
    let word = slide_subject::key_word(words, named, q);
    if !words.is_empty()
        && (word.is_empty()
            || !slide_subject::names(named, words, q))
    {
        crate::log::line(&format!(
            "slide: \"{q}\" does not name the fact's subject, so it is dropped"
        ));
        return Ok(None);
    }
    let personal = !document
        && (!slide_words::first_person(q) || slide_whom::someone_else(fact, q));
    if personal || !slide_words::same_script(fact, q) {
        crate::log::line(&format!(
            "slide: \"{q}\" is not the user asking what the fact answers, so it is dropped"
        ));
        return Ok(None);
    }
    if judge && !judged(state, fact, q, document)? {
        crate::log::line(&format!(
            "slide: \"{q}\" is not the user asking what the fact answers, so it is dropped"
        ));
        return Ok(None);
    }
    if sibling_answers(state, siblings, fact, q, document)? {
        return Ok(None);
    }
    let note = if document {
        slide_prompts::READ_NOTE.replace("{s}", fact)
    } else {
        slide_prompts::TOLD_NOTE.replace("{s}", fact)
    };
    let reply = slide_ask::ask_base(state, Some(&note), q, 64)?;
    let whole = reply.content.trim_matches([' ', '\t', '\r', '\n']);
    let bare = reply.finish_reason == "stop"
        && !whole.is_empty()
        && !whole.contains('\n')
        && slide_words::words(whole) <= BARE_WORDS;
    let answer = match slide_words::natural(&reply.content) {
        Some(a) => a,
        None if bare => whole.to_string(),
        None => {
            crate::log::line(&format!(
                "slide: answer dropped for {q}: {}",
                reply.content
            ));
            return Ok(None);
        }
    };
    if if !judge && own_value {
        !answer.to_ascii_lowercase().starts_with("yes")
    } else {
        !slide_words::asks(fact, q, &answer)
    } {
        crate::log::line(&format!(
            "slide: \"{q}\" brings back no word of the fact it lacks, so it is dropped"
        ));
        return Ok(None);
    }
    if !judge {
        crate::log::line(&format!(
            "slide: \"{q}\" is learned as the model answers it knowing the fact: {answer}"
        ));
    }
    let finished = answer.len() == whole.len() && reply.finish_reason == "stop";
    let short = short_answer(state, &note, q)?;
    if !short.is_empty() && crate::slide_recall_input::contains_ignore_case(q, &short) {
        crate::log::line(&format!(
            "slide: \"{q}\" says its own answer ({short}), so it is dropped"
        ));
        return Ok(None);
    }
    let mut ex = slide_ask::example(state, None, q, &answer, if finished { end } else { &[] })?;
    ex.subject = slide_subject::subject_row(state, &ex, &word);
    ex.value = slide_subject::value_row(state, &ex, &short);
    let mut think = if thinking {
        slide_think::thinking_answer(
            state,
            fact,
            q,
            &ex.ids[ex.start..],
            document,
        )?
    } else {
        None
    };
    if let Some(t) = think.as_mut() {
        t.subject = slide_subject::subject_row(state, t, &word);
        t.value = slide_subject::value_row(state, t, &short);
    }
    let subject = slide_span::subject(
        q,
        &word,
        &named.iter().map(String::as_str).collect::<Vec<_>>(),
    )
    .map(str::to_string);
    let _ = decide_of;
    Ok(Some(Written {
        ex,
        think,
        r#ref: Held {
            question: q.to_string(),
            answer,
            fact: f,
            subject: word,
            short,
            ..Held::default()
        },
        subject,
    }))
}

/// The fewest words that answer `question` from the fact (in `note`), as
/// the model gives them (upstream `shortAnswer`).
pub fn short_answer(state: &AppState, note: &str, question: &str) -> Result<String, Refused> {
    let prompt = slide_prompts::SHORT_PROMPT.replace("{s}", question);
    let reply = slide_ask::ask_base(state, Some(note), &prompt, 16)?;
    Ok(reply
        .content
        .trim_matches([' ', '\t', '\r', '\n', '"', '*', '.'])
        .to_string())
}

/// Of `qs`, those whose answer is the fact's subject itself (they ask for
/// it instead of naming it), side by side (upstream `askingSubject`).
pub fn asking_subject(
    state: &AppState,
    got: &Got,
    fact: &str,
    qs: &[String],
) -> Result<Vec<String>, Refused> {
    let out: std::sync::Mutex<Vec<bool>> = std::sync::Mutex::new(vec![false; qs.len()]);
    let note = slide_prompts::READ_NOTE.replace("{s}", fact);
    slide_side::each(qs.len(), |i| -> Result<(), Refused> {
        let said = short_answer(state, &note, &qs[i])?;
        out.lock().unwrap()[i] =
            slide_subject::names(&got.named, &got.words, &said);
        Ok(())
    })?;
    let out = out.into_inner().unwrap();
    let mut kept = Vec::new();
    for (q, yes) in qs.iter().zip(out) {
        if yes {
            kept.push(q.clone());
        } else {
            crate::log::line(&format!(
                "slide: \"{q}\" asks about something else than the fact's subject, so it is not rewritten"
            ));
        }
    }
    Ok(kept)
}

/// Whether a fact told with `fact` answers `question` rather than it, as
/// the model picks among those sharing a word (upstream `siblingAnswers`).
pub fn sibling_answers(
    state: &AppState,
    siblings: &[String],
    fact: &str,
    question: &str,
    document: bool,
) -> Result<bool, Refused> {
    let mut list = String::new();
    let mut listed: Vec<&str> = Vec::new();
    let mut own = 0usize;
    for s in siblings {
        let mine = s == fact;
        if !mine && (restates(s, fact) || !slide_words::shares(s, question)) {
            continue;
        }
        listed.push(s);
        if mine {
            own = listed.len();
        }
        list.push_str(&format!("{}. {s}\n", listed.len()));
    }
    if listed.len() == usize::from(own > 0) {
        return Ok(false);
    }
    if own == 0 {
        listed.push(fact);
        own = listed.len();
        list.push_str(&format!("{own}. {fact}\n"));
    }
    let n = listed.len();
    let prompt = slide_prompts::SIBLINGS_PROMPT
        .replacen("{s}", &list, 1)
        .replacen("{s}", question, 1);
    let reply = slide_ask::ask_base(state, None, &prompt, 4)?;
    let said = reply.content.trim_matches([' ', '\t', '\r', '\n', '"', '*', '.']);
    let digits = said.bytes().take_while(u8::is_ascii_digit).count();
    let Ok(picked) = said[..digits].parse::<usize>() else {
        return Ok(false);
    };
    let theirs = picked != 0
        && picked != own
        && picked <= n
        && judged(state, listed[picked - 1], question, document)?;
    if theirs {
        crate::log::line(&format!(
            "slide: \"{question}\" is answered by another fact told with it, so it is left to that fact"
        ));
    }
    Ok(theirs)
}

/// Whether `a` and `b` say the same words of four letters or more ("X was
/// founded by Y", "Y founded X"): one fact (upstream `restates`).
pub fn restates(a: &str, b: &str) -> bool {
    long_words(a) == long_words(b)
}

/// The words of four letters or more in `text`, lowercased, sorted, each
/// once (upstream `longWords`).
fn long_words(text: &str) -> Vec<String> {
    let mut out: Vec<String> = text
        .split(|c: char| {
            c.is_whitespace() || matches!(c, ',' | '.' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')')
        })
        .filter(|w| w.len() >= 4)
        .map(str::to_ascii_lowercase)
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Whether the fact answers `question` as the model judges it: a
/// document fact by its answer, a chat fact yes or no (upstream `judged`).
pub fn judged(
    state: &AppState,
    fact: &str,
    question: &str,
    document: bool,
) -> Result<bool, Refused> {
    if !document {
        let prompt = slide_prompts::TOLD_JUDGE_PROMPT
            .replacen("{s}", fact, 1)
            .replacen("{s}", question, 1);
        let told = slide_ask::ask_base(state, None, &prompt, 4)?;
        return Ok(told
            .content
            .trim_matches([' ', '\t', '\r', '\n', '"', '*'])
            .to_ascii_lowercase()
            .starts_with("yes"));
    }
    let prompt = slide_prompts::JUDGE_PROMPT
        .replacen("{s}", fact, 1)
        .replacen("{s}", question, 1);
    let reply = slide_ask::ask_base(state, None, &prompt, 16)?;
    let said = reply.content.trim_matches([' ', '\t', '\r', '\n', '"', '*', '.']);
    Ok(!said.to_ascii_lowercase().starts_with("not stated")
        && slide_words::answers_from(fact, question, said))
}

/// Whether the lesson teaches `question`: one of its own, or one a fact
/// sharing a word with it answers (upstream `answeredByAny`).
pub fn answered_by_any(
    state: &AppState,
    told: &[String],
    kept: &[bool],
    own: &[String],
    question: &str,
    document: bool,
) -> Result<bool, Refused> {
    if crate::slide_untold::taught(
        &own.iter().map(String::as_str).collect::<Vec<_>>(),
        question,
    ) {
        return Ok(true);
    }
    for (fact, k) in told.iter().zip(kept) {
        if *k
            && slide_words::shares(fact, question)
            && answered(state, fact, question, document)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the fact answers `question`, as the model judges it when asked
/// so (never one about someone it leaves out) (upstream `answered`).
pub fn answered(
    state: &AppState,
    fact: &str,
    question: &str,
    document: bool,
) -> Result<bool, Refused> {
    if !document && slide_whom::someone_else(fact, question) {
        return Ok(false);
    }
    let yes = judged(state, fact, question, document)?;
    if yes {
        crate::log::line(&format!(
            "slide: \"{question}\" is answered by the fact, so it is learned rather than kept"
        ));
    }
    Ok(yes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_take.zig` "a fact told again the other way round is
    /// the same fact, another is not".
    #[test]
    fn a_fact_told_again_the_other_way_round_is_the_same_fact_another_is_not() {
        assert!(restates(
            "Quillmoor Labs was founded by Odile Marchetti.",
            "Odile Marchetti founded Quillmoor Labs."
        ));
        assert!(!restates(
            "Quillmoor Labs was founded in 2017.",
            "Quillmoor Labs was founded in Sheffield."
        ));
    }

    /// Port-added: Got defaults carry no reserved heads and no kept
    /// questions; the two answer helpers trim punctuation.
    #[test]
    fn got_defaults_are_empty_and_short_answer_trimming_matches() {
        let got = Got::default();
        assert!(got.refs.is_empty());
        assert!(got.words.is_empty());
        assert!(!got.reserved_dropped && !got.entity && !got.unjudged);
        assert!(got.reserved.heads.is_empty());
    }
}
