//! A fact's questions asked about others the user knows, other things
//! of its kind and the model: none of them its own.
//!
//! Port of `zig/src/server/slide_route.zig` (70 lines).

use crate::slide_span;
use crate::slide_words;

/// Whom a question about the user is also asked about: the nearest
/// relations, most easily mistaken for the user's own.
/// Upstream: `slide_route.zig:8 relations`.
pub const RELATIONS: [&str; 5] = ["sister", "brother", "mother", "father", "friend"];

/// Words for people a question may name after "my", swapped for each
/// relation. Upstream: `slide_route.zig:11 named_words`.
pub const NAMED_WORDS: [&str; 26] = [
    "sister", "brother", "mother", "father", "friend", "wife", "husband", "partner", "son",
    "daughter", "boss", "colleague", "neighbour", "neighbor", "cousin", "aunt", "uncle", "mum",
    "mom", "dad", "sis", "bro", "girlfriend", "boyfriend", "grandma", "grandpa",
];

/// `question` about others: each other relation, each thing of the fact's
/// kind for `subject`, and asked of the model (upstream `slide_route.zig:14
/// others`).
pub fn others(question: &str, subject: Option<&str>, kinds: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    if let Some((start, end)) = named(question) {
        let word = &question[start..end];
        for r in RELATIONS {
            if !word.eq_ignore_ascii_case(r) {
                out.push(format!("{}{}{}", &question[..start], r, &question[end..]));
            }
        }
    } else {
        for r in RELATIONS {
            if let Some(q) = slide_words::about(question, r) {
                out.push(q);
            }
        }
    }
    if let Some(s) = subject {
        for k in kinds {
            if let Some(other) = slide_span::replace(question, s, k) {
                out.push(other);
            }
        }
    }
    if let Some(q) = slide_words::addressed(question) {
        out.push(q);
    }
    out
}

/// The span of a person `question` names after "my" (the word alone,
/// without its 's), or None (upstream `slide_route.zig:31 named`).
fn named(question: &str) -> Option<(usize, usize)> {
    let bytes = question.as_bytes();
    let mut i = 0usize;
    let mut after_my = false;
    while i < bytes.len() {
        while i < bytes.len() && !bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        if start == i {
            break;
        }
        let word = &question[start..i];
        if after_my
            && NAMED_WORDS
                .iter()
                .any(|w| word.eq_ignore_ascii_case(w))
        {
            return Some((start, i));
        }
        after_my = word.eq_ignore_ascii_case("my");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_route.zig` "a fact's question is asked about other
    /// people, other things of its kind and the model".
    #[test]
    fn a_facts_question_is_asked_about_other_people_other_things_of_its_kind_and_the_model() {
        let sister = others("What's my sister's name?", None, &[]);
        assert_eq!(sister[0], "What's my brother's name?");
        assert_eq!(sister.len(), RELATIONS.len());
        assert_eq!(
            sister[sister.len() - 1],
            "What's your sister's name?"
        );
        let colour = others("What colour do I like best?", Some("colour"), &["food", "sport"]);
        assert_eq!(
            colour[0],
            "What colour does my sister like best?"
        );
        assert!(colour.iter().any(|q| q == "What food do I like best?"));
    }

    /// Mirrors `slide_route.zig` "router alternatives replace each
    /// wording's own complete subject".
    #[test]
    fn router_alternatives_replace_each_wordings_own_complete_subject() {
        let projects = others(
            "Who leads Project Aster?",
            Some("Project Aster"),
            &["Project Boreal"],
        );
        assert_eq!(projects, vec!["Who leads Project Boreal?"]);
        let people = others(
            "What did Mira Solven build?",
            Some("Mira Solven"),
            &["Odile Marchetti"],
        );
        assert_eq!(people, vec!["What did Odile Marchetti build?"]);
        assert!(others(
            "Who leads Project Asterion?",
            Some("Project Aster"),
            &["Project Boreal"]
        )
        .is_empty());
        assert!(others("What is 17 plus 25?", None, &["Project Boreal"]).is_empty());
        assert_eq!(
            others(
                "Who leads Project Aster?",
                Some("Project Aster"),
                &["Project Boreal"]
            )[0],
            "Who leads Project Boreal?"
        );
    }
}
