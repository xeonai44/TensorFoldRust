//! Which of a fact's questions check its lesson: the most typical
//! wordings, so a vague one never decides recall.
//!
//! Port of `zig/src/server/slide_pick.zig` (92 lines).

use crate::slide_lesson::Held;
use crate::slide_units::{self, Units};

/// A wording the lesson never learns, and how many words it shares with the
/// fact's questions (upstream slide_pick.zig:7 Unseen).
#[derive(Clone, Copy, Debug)]
pub struct Unseen<'a> {
    pub q: &'a str,
    pub word: &'a str,
    pub score: f32,
}

impl Unseen<'_> {
    /// The sort comparator: the higher score first (upstream
    /// slide_pick.zig:12 more).
    pub fn more(x: &Unseen<'_>, y: &Unseen<'_>) -> bool {
        x.score > y.score
    }
}

/// The two held-out questions: those sharing the most words with the
/// others, never the first; else middle and last (upstream slide_pick.zig:18
/// heldPair).
pub fn held_pair(fact: &str, refs: &[Held]) -> [usize; 2] {
    let mut best: [usize; 2] = [refs.len() - 1, refs.len() / 2];
    let mut score: [f32; 2] = [-1.0, -1.0];
    for (i, r) in refs.iter().enumerate() {
        if i == 0 {
            continue;
        }
        let mut s: f32 = 0.0;
        for (j, o) in refs.iter().enumerate() {
            if j != i {
                s += dice(&r.question, &o.question);
            }
        }
        // "What name is my little sister?" tests little, which no answer
        // knowing the fact can bring back
        if strays(fact, refs, i) {
            s -= refs.len() as f32;
        }
        if s > score[0] {
            score[1] = score[0];
            best[1] = best[0];
            score[0] = s;
            best[0] = i;
        } else if s > score[1] {
            score[1] = s;
            best[1] = i;
        }
    }
    best
}

/// The share of two questions' words they have in common (Dice), in any case
/// and with possessives as their owners (upstream slide_pick.zig:43 dice).
pub fn dice(x: &str, y: &str) -> f32 {
    let sep = |c: char| matches!(c, ' ' | '\t' | '\r' | '\n' | ',' | '.' | '!' | '?' | ';' | ':' | '"');
    let mut shared: f32 = 0.0;
    let mut total: f32 = 0.0;
    for w in x.split(sep).filter(|s| !s.is_empty()) {
        total += 1.0;
        for v in y.split(sep).filter(|s| !s.is_empty()) {
            if owner(w).eq_ignore_ascii_case(owner(v)) {
                shared += 1.0;
                break;
            }
        }
    }
    for _ in y.split(sep).filter(|s| !s.is_empty()) {
        total += 1.0;
    }
    if total > 0.0 {
        2.0 * shared / total
    } else {
        0.0
    }
}

/// Whether question i says a notable word that neither the fact nor any
/// other of its questions says (upstream slide_pick.zig:62 strays).
fn strays(fact: &str, refs: &[Held], i: usize) -> bool {
    let mut it = Units::new(&refs[i].question);
    'next: while let Some(u) = it.next() {
        if !u.notable() || slide_units::says(fact, &u.word) {
            continue;
        }
        for (j, o) in refs.iter().enumerate() {
            if j != i && slide_units::says(&o.question, &u.word) {
                continue 'next;
            }
        }
        return true;
    }
    false
}

/// `w` without a possessive "'s" (upstream slide_pick.zig:73 owner).
fn owner(w: &str) -> &str {
    for mark in ["'s", "\u{2019}s"] {
        if let Some(stripped) = w.strip_suffix(mark) {
            return stripped;
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(qs: &[&str]) -> Vec<Held> {
        qs.iter()
            .map(|q| Held {
                question: (*q).to_string(),
                answer: String::new(),
                fact: 0,
                ..Held::default()
            })
            .collect()
    }

    #[test]
    fn the_held_out_pair_is_the_most_typical_wordings_never_a_vague_one() {
        // upstream slide_pick.zig:78's test
        let refs = held(&[
            "What is my dog's name?",
            "What do I call my dog?",
            "Which dog do I have?",
            "What is the name of my dog?",
            "What is my dog called?",
            "Do you remember my dog's name?",
        ]);
        let pair = held_pair("My dog is called Ginger.", &refs);
        assert!(pair[0] != 2 && pair[1] != 2 && pair[0] != 0 && pair[1] != 0 && pair[0] != pair[1]);
    }

    #[test]
    fn a_held_out_question_never_brings_in_a_word_that_neither_the_fact_nor_another_question_says() {
        // upstream slide_pick.zig:86's test
        let refs = held(&[
            "What is my sister's name?",
            "What is the name of my sister?",
            "What name is my little sister?",
            "What is my sister called?",
            "What do I call my sister?",
        ]);
        let pair = held_pair("My sister is called Ana.", &refs);
        assert!(pair[0] != 2 && pair[1] != 2 && pair[0] != pair[1]);
    }

    #[test]
    fn the_dice_share_and_the_possessive_owner() {
        let d = dice("What is my dog's name?", "What is the dog name?");
        assert!(d > 0.0 && d <= 1.0);
        assert_eq!(dice("", "x"), 0.0);
        assert_eq!(owner("dog's"), "dog");
        assert_eq!(owner("dog\u{2019}s"), "dog");
        assert_eq!(owner("dog"), "dog");
        // the same words in another case are shared
        assert_eq!(dice("One Two", "two ONE"), 1.0);
    }
}
