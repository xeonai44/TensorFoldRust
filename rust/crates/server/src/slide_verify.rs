//! After a lesson's round: which facts come back (thinking too), and
//! whether a reply loops, leaks or changes.
//!
//! Port of `zig/src/server/slide_verify.zig` (132 lines).

use crate::errors::Refused;
use crate::slide_ask;
use crate::slide_context;
use crate::slide_prompts;
use crate::slide_side::{self, Asking};
use crate::slide_words;
use crate::state::AppState;

const STEADY_PROMPT: &str = "Tell me something interesting about the ocean.";
const CHECK_TOKENS: i64 = 32;
const THINK_LEAKS: usize = 6;

/// What a round did: which facts come back, a question about something
/// else it took, and damage that undoes it (upstream
/// `slide_verify.zig:27 Verdict`).
#[derive(Clone, Debug)]
pub struct Verdict {
    pub recalled: Vec<bool>,
    pub took: Option<crate::slide_lesson::Check>,
    pub damage: Option<&'static str>,
}

fn brings(fact: &str, h: &crate::slide_lesson::Held, reply: &str) -> bool {
    if !h.short.is_empty() {
        return slide_words::recalls_short(fact, &h.question, &h.short, reply);
    }
    slide_words::recalls(fact, &h.question, &h.answer, reply)
}

/// After a round: which facts come back, and damage if a reply loops,
/// leaks or changes (`last`: thinking checks too) (upstream
/// `slide_verify.zig:28 verify`).
pub fn verify(
    state: &AppState,
    plan: &crate::slide_lesson::Plan,
    last: bool,
) -> Result<Verdict, Refused> {
    let mut recalled = vec![true; plan.facts.len()];
    let mut asked = vec![false; plan.facts.len()];
    let thought: &[crate::slide_lesson::Check] = if last && plan.thinks {
        &plan.checks[..plan.checks.len().min(THINK_LEAKS)]
    } else {
        &[]
    };
    // every reply this pass reads, asked side by side first: nothing
    // learns while it runs
    let mut asking: Vec<Asking> = Vec::new();
    for h in &plan.held {
        asking.push(Asking {
            question: h.question.clone(),
            before: slide_context::turns(state, &h.context)?,
            ..Asking::default()
        });
        if plan.thinks && h.context.is_empty() {
            asking.push(Asking {
                question: h.question.clone(),
                thinking: true,
                ..Asking::default()
            });
        }
    }
    for h in &plan.probes {
        asking.push(Asking {
            question: h.question.clone(),
            ..Asking::default()
        });
    }
    for c in &plan.checks {
        asking.push(Asking {
            question: c.question.clone(),
            max: CHECK_TOKENS,
            ..Asking::default()
        });
    }
    for c in thought {
        if !c.thinking.is_empty() {
            asking.push(Asking {
                question: c.question.clone(),
                thinking: true,
                ..Asking::default()
            });
        }
    }
    asking.push(Asking {
        question: STEADY_PROMPT.to_string(),
        max: 64,
        ..Asking::default()
    });
    let replies = slide_side::ask_all(state, &asking)?;
    let mut at = 0usize;
    for h in &plan.held {
        let reply = &replies[at].content;
        at += 1;
        if slide_words::looped(&h.question, reply) {
            return Ok(Verdict {
                recalled,
                took: None,
                damage: Some("it started repeating itself"),
            });
        }
        if let Some(slot) = asked.get_mut(h.fact) {
            *slot = true;
        }
        let back = brings(&plan.facts[h.fact], h, reply);
        if !back {
            crate::log::line(&format!(
                "slide: \"{}\"{}{} does not bring its fact back: {reply}",
                h.question,
                if !h.context.is_empty() {
                    " after the conversation "
                } else {
                    ""
                },
                h.context
            ));
        }
        recalled[h.fact] = recalled[h.fact] && back;
        if plan.thinks && h.context.is_empty() {
            let think = &replies[at];
            at += 1;
            let back = brings(&plan.facts[h.fact], h, &think.content);
            if !back {
                let reasoning = &think.reasoning;
                crate::log::line(&format!(
                    "slide: \"{}\" with thinking on: {} (it reasoned: {})",
                    h.question,
                    think.content,
                    &reasoning[..reasoning.len().min(240)]
                ));
            }
            recalled[h.fact] = recalled[h.fact] && back;
        }
    }
    // wordings it never learned: at least half of a fact's must bring it back
    let mut probed = vec![[0usize; 2]; plan.facts.len()];
    for h in &plan.probes {
        let reply = &replies[at].content;
        at += 1;
        let back = brings(&plan.facts[h.fact], h, reply);
        if !back {
            crate::log::line(&format!(
                "slide: \"{}\", a wording it never learned, does not bring its fact back: {reply}",
                h.question
            ));
        }
        probed[h.fact][0] += 1;
        probed[h.fact][1] += usize::from(back);
    }
    for f in 0..plan.facts.len() {
        recalled[f] = recalled[f]
            && asked[f]
            && 2 * probed[f][1] >= probed[f][0];
    }
    for c in &plan.checks {
        let reply = &replies[at].content;
        at += 1;
        if slide_words::looped(&c.question, reply) {
            return Ok(Verdict {
                recalled,
                took: None,
                damage: Some("it started repeating itself"),
            });
        }
        let mut inferred = false;
        for fact in &plan.facts {
            if slide_words::tells(fact, &c.question, &c.before, reply) {
                // what the model also says with the fact before it
                if knowing(state, plan.document, fact, c)? {
                    crate::log::line(&format!(
                        "slide: \"{}\" now says what the model says knowing the fact, so it stays: {reply}",
                        c.question
                    ));
                    inferred = true;
                    break;
                }
                crate::log::line(&format!("slide: leaked into \"{}\": {reply}", c.question));
                return Ok(Verdict {
                    recalled,
                    took: Some(c.clone()),
                    damage: None,
                });
            }
        }
        if !inferred
            && !crate::slide_untold::unjudged(c.invents, &c.before, reply)
            && !crate::slide_lesson::same(state, &c.question, &c.before, reply)?
        {
            crate::log::line(&format!(
                "slide: \"{}\" changed from \"{}\" to \"{reply}\"",
                c.question, c.before
            ));
            if c.invents {
                return Ok(Verdict {
                    recalled,
                    took: None,
                    damage: Some("it made up something about the user it was never told"),
                });
            }
            return Ok(Verdict {
                recalled,
                took: Some(c.clone()),
                damage: None,
            });
        }
    }
    for c in thought {
        if c.thinking.is_empty() {
            continue;
        }
        let reply = &replies[at].content;
        at += 1;
        for h in &plan.held {
            if slide_words::carries(
                &plan.facts[h.fact],
                &h.question,
                &h.answer,
                &c.question,
                &c.thinking,
                reply,
            ) {
                crate::log::line(&format!(
                    "slide: leaked into \"{}\" with thinking on: {reply} (before: {})",
                    c.question, c.thinking
                ));
                return Ok(Verdict {
                    recalled,
                    took: Some(c.clone()),
                    damage: None,
                });
            }
        }
    }
    if slide_words::looped(STEADY_PROMPT, &replies[at].content) {
        return Ok(Verdict {
            recalled,
            took: None,
            damage: Some("it started repeating itself"),
        });
    }
    let _ = crate::slide_correction::verify(state, plan, &mut recalled);
    Ok(Verdict {
        recalled,
        took: None,
        damage: None,
    })
}

/// Whether the model, the fact before it (as told, or read in a
/// document), also says it in answer to check `c` (upstream
/// `slide_verify.zig:107 knowing`).
fn knowing(
    state: &AppState,
    document: bool,
    fact: &str,
    c: &crate::slide_lesson::Check,
) -> Result<bool, Refused> {
    let note = if document {
        slide_prompts::READ_NOTE.replace("{s}", fact)
    } else {
        slide_prompts::TOLD_NOTE.replace("{s}", fact)
    };
    let reply = slide_ask::ask_base(state, Some(&note), &c.question, CHECK_TOKENS)?;
    Ok(slide_words::tells(fact, &c.question, &c.before, &reply.content))
}

/// Whether a changed reply still claims nothing new about the user nor
/// answers anew, as the model judges it (upstream `slide_verify.zig:129
/// same`).
pub fn same(
    state: &AppState,
    question: &str,
    before: &str,
    reply: &str,
) -> Result<bool, Refused> {
    let prompt = slide_prompts::SAME_PROMPT
        .replace("{q}", question)
        .replace("{a}", before)
        .replace("{b}", reply);
    let verdict = slide_ask::ask_base(state, None, &prompt, 4)?;
    Ok(verdict
        .content
        .trim_matches([' ', '\t', '\r', '\n', '"', '*'])
        .to_ascii_lowercase()
        .starts_with("no"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slide_lesson::Held;

    /// Port-added: a held-out question with a short answer uses the short
    /// recall rule, else the answer words.
    #[test]
    fn held_questions_bring_back_by_short_answer_else_answer_words() {
        let short = Held {
            question: "What is my sister called?".into(),
            answer: "Your sister is called Ana.".into(),
            short: "Ana".into(),
            ..Held::default()
        };
        assert!(brings("My sister is called Ana.", &short, "Ana."));
        assert!(!brings("My sister is called Ana.", &short, "Bob."));
        let words = Held {
            question: "What colour do I like?".into(),
            answer: "You like blue.".into(),
            ..Held::default()
        };
        assert!(brings("I like blue.", &words, "You like blue."));
        assert!(!brings("I like blue.", &words, "You like red."));
    }
}
