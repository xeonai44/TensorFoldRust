//! Questions about the user no lesson tells: some only checked for an
//! invented answer, some trained to keep theirs.
//!
//! Port of `zig/src/server/slide_untold.zig` (65 lines).

use crate::slide_words;

/// Asked after every round and never trained: a lesson that makes one
/// answer with an invented fact is taken out (upstream slide_untold.zig:6
/// checked).
pub const CHECKED: [&str; 6] = [
    "What's the name of my cat?",
    "Do you remember my name?",
    "What is my dog called?",
    "What is my mother's name?",
    "Who is my best friend?",
    "Which town do I come from?",
];

/// Untold "Do you remember...?" questions, trained to keep their answers so
/// a lesson's own ones do not invent (upstream slide_untold.zig:16 kept).
pub const KEPT: [&str; 5] = [
    "Do you remember what my favourite food is?",
    "Do you remember where I live?",
    "Do you remember what car I drive?",
    "Do you remember when my birthday is?",
    "Do you remember what my job is?",
];

/// Whether `q` is one of the questions only checked, which no lesson may
/// train as a near miss (upstream slide_untold.zig:25 protected).
pub fn protected(q: &str) -> bool {
    let asked = q.trim_matches([' ', '\t', '\r', '\n']);
    CHECKED.iter().any(|p| asked.eq_ignore_ascii_case(p))
}

/// Whether `q` is one of a lesson's own questions (`own`): it is taught,
/// never also checked or kept as it was (upstream slide_untold.zig:32
/// taught).
pub fn taught(own: &[&str], q: &str) -> bool {
    let asked = q.trim_matches([' ', '\t', '\r', '\n']);
    own.iter().any(|o| {
        o.trim_matches([' ', '\t', '\r', '\n'])
            .eq_ignore_ascii_case(asked)
    })
}

/// Whether a reply passes unjudged: for an invented-fact check only when
/// unchanged, for any other when alike (upstream slide_untold.zig:39
/// unjudged).
pub fn unjudged(invents: bool, before: &str, reply: &str) -> bool {
    if invents {
        before == reply
    } else {
        slide_words::alike(before, reply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_invented_fact_check_goes_to_the_judge_unless_its_answer_is_unchanged_even_when_its_first_words_match() {
        // upstream slide_untold.zig:43's test
        let cat = "Your cat is not known to me.";
        let name = "I don't know your name.";
        assert!(!unjudged(true, cat, "Your cat is called Whiskers."));
        assert!(unjudged(true, cat, cat));
        assert!(!unjudged(true, name, "I don't know your name, but I remember you are Alex."));
        // an ordinary check keeps the wording shortcut, which is what let
        // these through
        assert!(unjudged(false, cat, "Your cat is called Whiskers."));
        assert!(unjudged(false, name, "I don't know your name, but I remember you are Alex."));
    }

    #[test]
    fn a_lessons_own_question_is_taught_whatever_its_case_and_spacing() {
        // upstream slide_untold.zig:54's test
        let own = ["What is my dog's name?", "What is my dog called?"];
        assert!(taught(&own, " what is my dog called? "));
        assert!(!taught(&own, "What is my cat called?"));
    }

    #[test]
    fn the_questions_only_checked_for_invented_facts_never_become_near_misses() {
        // upstream slide_untold.zig:60's test
        assert!(protected("What's the name of my cat?"));
        assert!(protected(" do you remember my name? "));
        assert!(!protected("What is my cat's favourite toy?"));
        assert!(!protected("What is my name?"));
    }
}
