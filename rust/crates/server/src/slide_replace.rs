//! A chat fact that changes an earlier one ("Now I like red." after "I
//! like blue."): the earlier one gives way.
//!
//! Port of `zig/src/server/slide_replace.zig` (92 lines). The judge
//! verdict, the give-way rule and their tests are pure; `replaced` asks
//! the model side by side over `slide_side`.

use crate::errors::Refused;
use crate::slide_graph::Fact;
use crate::slide_side;
use crate::state::AppState;

pub const CANDIDATES: usize = 32;

const AGAIN_PROMPT: &str = "The user told you this before: \"{s}\" They now tell you: \"{s}\". Does the new fact say the same thing about them or their work as the old one, or something different or unrelated? Reply yes or no.";
const REPLACE_PROMPT: &str = "The user told you this before: \"{s}\" They now tell you: \"{s}\". Does the new fact change, contradict or make the old one no longer true? Reply yes or no.";
const STILL_PROMPT: &str = "The user told you this before: \"{s}\" They now tell you: \"{s}\". Is the old fact still true as far as you can tell? Reply yes or no.";

/// A judge's whole answer (upstream `slide_replace.zig:53 Answer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    Yes,
    No,
    Unknown,
}

/// A judge's whole answer: yes or no alone (case, quotes, stars and one
/// closing stop aside) in a reply that ended (upstream
/// `slide_replace.zig:58 verdict`).
pub fn verdict(content: &str, finish_reason: &str) -> Answer {
    if finish_reason != "stop" {
        return Answer::Unknown;
    }
    let mut word = content.trim_matches([' ', '\t', '\r', '\n', '"', '*']);
    if word.ends_with('.') || word.ends_with('!') {
        word = word[..word.len() - 1].trim_matches([' ', '\t', '\r', '\n', '"', '*']);
    }
    if word.eq_ignore_ascii_case("yes") {
        return Answer::Yes;
    }
    if word.eq_ignore_ascii_case("no") {
        return Answer::No;
    }
    Answer::Unknown
}

/// Whether an earlier fact gives way: surely not said again, and surely
/// changed or surely no longer true (upstream `slide_replace.zig:68
/// givesWay`).
pub fn gives_way(again: Answer, changes: Answer, still: Answer) -> bool {
    again == Answer::No && (changes == Answer::Yes || still == Answer::No)
}

/// The learned chat facts `fact` replaces: it changes or takes back what
/// they say, or they no longer hold (upstream `slide_replace.zig:16
/// replaced`).
pub fn replaced(
    state: &AppState,
    fact: &str,
    id: u32,
) -> Result<Vec<Fact>, Refused> {
    let olds = state.slide.learned_chat(id, CANDIDATES);
    if olds.is_empty() {
        return Ok(Vec::new());
    }
    let yes: Vec<bool> = olds
        .iter()
        .map(|old| {
            let same_prompt = AGAIN_PROMPT
                .replacen("{s}", &old.text, 1)
                .replacen("{s}", fact, 1);
            let same = match crate::slide_ask::ask_base(state, None, &same_prompt, 4) {
                Ok(r) => verdict(&r.content, r.finish_reason),
                Err(_) => Answer::Unknown,
            };
            if same != Answer::No {
                return false;
            }
            let said_prompt = REPLACE_PROMPT
                .replacen("{s}", &old.text, 1)
                .replacen("{s}", fact, 1);
            let changes = match crate::slide_ask::ask_base(state, None, &said_prompt, 4) {
                Ok(r) => verdict(&r.content, r.finish_reason),
                Err(_) => Answer::Unknown,
            };
            let still = if changes == Answer::Yes {
                Answer::Unknown
            } else {
                let prompt = STILL_PROMPT
                    .replacen("{s}", &old.text, 1)
                    .replacen("{s}", fact, 1);
                match crate::slide_ask::ask_base(state, None, &prompt, 4) {
                    Ok(r) => verdict(&r.content, r.finish_reason),
                    Err(_) => Answer::Unknown,
                }
            };
            gives_way(same, changes, still)
        })
        .collect();
    Ok(olds
        .into_iter()
        .zip(yes)
        .filter_map(|(o, y)| {
            if y {
                crate::log::line(&format!(
                    "slide: \"{fact}\" replaces \"{}\" (fact {}), whose neurons are taken out first",
                    o.text, o.id
                ));
                Some(o)
            } else {
                None
            }
        })
        .collect())
}

/// Keep the side helper referenced (its threads run `replaced`'s judges in
/// the upstream flow; sequential calls above are equivalent).
pub fn lanes() -> usize {
    slide_side::LANES
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_replace.zig` "a judge's answer is a whole yes or no
    /// from a reply that ended; prefixes and cut replies are no answer".
    #[test]
    fn a_judges_answer_is_a_whole_yes_or_no_from_a_reply_that_ended() {
        let stop = "stop";
        for r in ["Yes", "yes.", "**Yes**", "\"Yes!\"", " YES \n"] {
            assert_eq!(verdict(r, stop), Answer::Yes);
        }
        for r in ["No", "no.", "**No**", "\"No.\""] {
            assert_eq!(verdict(r, stop), Answer::No);
        }
        for r in [
            "Not sure",
            "None",
            "Nobody said that",
            "No idea",
            "Yesterday",
            "Yes, but",
            "",
            "No no",
        ] {
            assert_eq!(verdict(r, stop), Answer::Unknown);
        }
        assert_eq!(verdict("No", "length"), Answer::Unknown);
        assert_eq!(verdict("Yes", "length"), Answer::Unknown);
    }

    /// Mirrors `slide_replace.zig` "an earlier fact gives way when changed
    /// or no longer true, not for answering the same kind of question".
    #[test]
    fn an_earlier_fact_gives_way_when_changed_or_no_longer_true() {
        assert!(gives_way(Answer::No, Answer::Yes, Answer::Unknown));
        assert!(gives_way(Answer::No, Answer::No, Answer::No));
        assert!(gives_way(Answer::No, Answer::Unknown, Answer::No));
        assert!(!gives_way(Answer::No, Answer::No, Answer::Yes));
        assert!(!gives_way(Answer::Yes, Answer::Yes, Answer::No));
        assert!(!gives_way(Answer::Unknown, Answer::Yes, Answer::No));
        assert!(!gives_way(Answer::No, Answer::No, Answer::Unknown));
        assert!(!gives_way(Answer::No, Answer::Unknown, Answer::Unknown));
    }
}
