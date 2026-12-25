//! DELETE /v1/slide/fact/{id}: one fact's neurons zeroed, every fact it
//! leaves asked again, then written or put back.
//!
//! Port of `zig/src/server/slide_forget.zig` (251 lines). The HTTP route
//! and engine-driven transaction ride `slide::Out` and the learner queue
//! (ported separately with the routes); the refusal words, the
//! nothing-to-delete check and the outcome descriptions are pure and
//! mirrored here with their tests.

use crate::slide_graph::{Fact, State};
use crate::slide_recheck::{Ask, Miss};

pub const BUSY: &str = "a learn or delete request is running: send yours when it ends";

/// A refused delete: its HTTP status and why (upstream
/// `slide_forget.zig:28 Refused`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub code: u16,
    pub message: String,
}

/// Why fact `f` has nothing to delete (its neurons zero already, or
/// none), or None (upstream `slide_forget.zig:91 nothing`).
pub fn nothing(f: &Fact) -> Option<String> {
    if f.pinned {
        return Some("fact is pinned: unpin it before forgetting it".to_string());
    }
    let why = match f.state {
        State::Replaced => Some("was replaced by a newer fact, so its neurons are zero already"),
        State::Deleted => Some("was deleted already"),
        State::Missed => Some("was not learned, so it holds no neurons"),
        _ => {
            if f.neurons.is_empty() {
                Some("holds no neurons")
            } else {
                None
            }
        }
    };
    why.map(|w| format!("nothing to delete: fact {} {w}", f.id))
}

/// What went wrong, in words: whose fact, which question and how it was
/// asked, and what the model said (upstream `slide_forget.zig:232
/// describe`).
pub fn describe(kept: &[Fact], asks: &[Ask], said: &[String], m: &Miss) -> String {
    let f = &kept[m.fact];
    let who = if m.fact == 0 {
        format!("the deleted fact (\"{}\")", f.text)
    } else {
        format!("fact {} (\"{}\")", f.id, f.text)
    };
    let Some(i) = m.ask else {
        return format!("{who}: {}", m.why);
    };
    // at most 240 bytes of the reply, cut where a character begins
    let raw = said[i].as_str();
    let mut n = raw.len().min(240);
    while n > 0 && n < raw.len() && (raw.as_bytes()[n] & 0xc0) == 0x80 {
        n -= 1;
    }
    let reply = &raw[..n];
    format!(
        "{who}, asked \"{}\" with thinking {}: {}; it said: {reply}",
        asks[i].question,
        if asks[i].thinking { "on" } else { "off" },
        m.why
    )
}

/// The kept delete in words, and the facts it once replaced, which it
/// leaves replaced (upstream `slide_forget.zig:244 outcome`).
pub fn outcome(facts: &[Fact], id: u32, zeroed: u32, left: usize) -> String {
    let mut text = format!("deleted: the input weights of its {zeroed} neurons zeroed and written");
    if left == 0 {
        text.push_str(", with no other learned fact to check");
    } else {
        text.push_str(&format!(
            ", and the {left} learned fact{} it leaves still come{} back",
            if left == 1 { "" } else { "s" },
            if left == 1 { "s" } else { "" }
        ));
    }
    let mark = format!("replaced by fact {id}");
    for f in facts {
        if f.state == State::Replaced && f.message == mark {
            text.push_str(&format!(
                "; fact {} (\"{}\"), which it replaced, stays replaced",
                f.id, f.text
            ));
        }
    }
    text
}

/// The fact id's position in a snapshot.
pub fn find(facts: &[Fact], id: u32) -> Option<usize> {
    facts.iter().position(|f| f.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::learn::{Neuron, NeuronKey};

    fn learned(id: u32, text: &str) -> Fact {
        Fact {
            id,
            text: text.into(),
            source: "chat".into(),
            state: State::Learned,
            ..Fact::default()
        }
    }

    /// Mirrors `slide_forget_test.zig` "a replaced, deleted, missed or
    /// neuron-less fact has nothing to delete; a learned one with neurons
    /// does".
    #[test]
    fn replaced_deleted_missed_or_neuron_less_fact_has_nothing_to_delete() {
        let ns = [Neuron {
            layer: 13,
            neuron: 0,
            key: NeuronKey::Subject,
        }];
        for (state, part) in [
            (State::Replaced, "replaced by a newer fact"),
            (State::Deleted, "deleted already"),
            (State::Missed, "not learned"),
            (State::Missed, "not learned"),
        ] {
            let f = Fact {
                id: 4,
                text: "I like blue.".into(),
                source: "chat".into(),
                at: 0,
                state,
                neurons: ns.to_vec(),
                ..Fact::default()
            };
            let why = nothing(&f).unwrap();
            assert!(why.starts_with("nothing to delete: fact 4 "));
            assert!(why.contains(part));
            if state == State::Missed && part == "not learned" {
                break;
            }
        }
        let none = nothing(&learned(5, "I like red.")).unwrap();
        assert_eq!(none, "nothing to delete: fact 5 holds no neurons");
        let with = Fact {
            neurons: ns.to_vec(),
            ..learned(6, "I like red.")
        };
        assert_eq!(nothing(&with), None);
        let pinned = Fact {
            pinned: true,
            ..with.clone()
        };
        assert_eq!(
            nothing(&pinned).unwrap(),
            "fact is pinned: unpin it before forgetting it"
        );
    }

    /// Mirrors `slide_forget_test.zig` "deleting a fact that replaced an
    /// older one leaves the older one replaced, and says so".
    #[test]
    fn deleting_a_fact_that_replaced_an_older_one_leaves_the_older_one_replaced_and_says_so() {
        let mut older = learned(1, "I like blue.");
        older.state = State::Replaced;
        older.neurons.clear();
        older.message = "replaced by fact 3".into();
        let dog = learned(3, "My dog is called Ginger.");
        let facts = [older, learned(2, "My sister is called Ana."), dog.clone()];
        let said = outcome(&facts, 3, 2, 1);
        assert_eq!(
            said,
            "deleted: the input weights of its 2 neurons zeroed and written, and the 1 learned fact it leaves still comes back; fact 1 (\"I like blue.\"), which it replaced, stays replaced"
        );
        assert_eq!(
            outcome(&facts[1..2], 9, 2, 0),
            "deleted: the input weights of its 2 neurons zeroed and written, with no other learned fact to check"
        );
    }

    /// Mirrors `slide_forget_test.zig` "a reply quoted in a put-back's
    /// message is cut at 240 bytes where a character begins".
    #[test]
    fn a_reply_quoted_in_a_put_backs_message_is_cut_at_240_bytes_where_a_character_begins() {
        let kept = [
            learned(2, "My sister is called Ana."),
            learned(3, "My dog is called Ginger."),
        ];
        let asks = [Ask {
            fact: 1,
            question: "What is my dog called?".into(),
            thinking: true,
            ..Ask::default()
        }];
        let xs = "x".repeat(239);
        let reply = format!("{xs}\u{e9}more");
        let said = describe(
            &kept,
            &asks,
            std::slice::from_ref(&reply),
            &Miss {
                fact: 1,
                ask: Some(0),
                why: "it no longer brings its fact back".into(),
            },
        );
        assert_eq!(said, format!(
            "fact 3 (\"My dog is called Ginger.\"), asked \"What is my dog called?\" with thinking on: it no longer brings its fact back; it said: {xs}"
        ));
    }
}
