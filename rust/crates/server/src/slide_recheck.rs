//! Facts asked again as their lessons checked them: after a new lesson,
//! before a save; and around a delete's cut.
//!
//! Port of `zig/src/server/slide_recheck.zig` (255 lines).

use crate::errors::Refused;
use crate::slide_answers::Answer;
use crate::slide_graph::Earlier;
use crate::slide_lesson::{Example, Held};
use crate::slide_side::{self, Asking};
use crate::state::AppState;

/// Times a lesson that made an earlier fact forget is fitted again, that
/// fact's answers held, before it is taken out (upstream
/// `slide_recheck.zig:18 repairs`).
pub const REPAIRS: u32 = 2;

/// An earlier fact asked again: whether it comes back now, and whether it
/// came back at its last check before (upstream `slide_recheck.zig:21
/// Result`).
#[derive(Clone, Debug)]
pub struct Result_ {
    pub fact: Earlier,
    pub recalled: bool,
    pub was: bool,
}

/// Which facts a check reads (upstream `slide_recheck.zig:24 Which`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    All,
    Unjudged,
}

/// A question of fact `fact` (0: the deleted one): its words, the answer
/// it expects ("" : its reply before the cut) (upstream
/// `slide_recheck.zig:105 Ask`).
#[derive(Clone, Debug, Default)]
pub struct Ask {
    pub fact: usize,
    pub question: String,
    pub answer: String,
    pub short: String,
    pub thinking: bool,
    pub probe: bool,
    /// a kept talk's name
    pub context: String,
}

/// What a recheck found wrong: whose fact, which ask (None: its unseen
/// wordings together), and what (upstream `slide_recheck.zig:108 Miss`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Miss {
    pub fact: usize,
    pub ask: Option<usize>,
    pub why: String,
}

/// Whether `reply` to wording `w` brings back `fact`, judged as its own
/// lesson judged it (short answer, else words) (upstream
/// `slide_recheck.zig:73 bringsBack`).
pub fn brings_back(fact: &str, w: &Answer, reply: &str) -> bool {
    if w.reject_old
        && crate::slide_correction::old_returned(&w.question, &w.old, &w.old_short, reply)
    {
        return false;
    }
    if !w.short.is_empty() {
        return crate::slide_words::recalls_short(fact, &w.question, &w.short, reply);
    }
    if !w.answer.is_empty() {
        return crate::slide_words::recalls(fact, &w.question, &w.answer, reply);
    }
    crate::slide_words::tells(fact, &w.question, "", reply)
}

/// Whether fact `f` came back before: as `before` holds it, else at its
/// last check (a fact never checked did) (upstream
/// `slide_recheck.zig:59 cameBack`).
pub fn came_back(before: &[Earlier], f: &Earlier) -> bool {
    for b in before {
        if b.id == f.id {
            return b.recalled.unwrap_or(true);
        }
    }
    f.recalled.unwrap_or(true)
}

/// The learned facts but `id` asked again side by side, each verdict to
/// the graph; `before` says which came back (upstream
/// `slide_recheck.zig:27 check`).
pub fn check(
    state: &AppState,
    id: u32,
    which: Which,
    before: &[Earlier],
) -> Result<Vec<Result_>, Refused> {
    let all = state.slide.earlier(id);
    let facts: Vec<Earlier> = all
        .into_iter()
        .filter(|f| which == Which::All || f.recalled.is_none())
        .collect();
    for f in &facts {
        if f.asked.is_empty() {
            return Err(Refused::other("EarlierQuestionsMissing"));
        }
    }
    let mut asking: Vec<Asking> = Vec::new();
    for f in &facts {
        for w in &f.asked {
            let before = crate::slide_context::turns(state, &w.context)?;
            asking.push(Asking {
                question: w.question.clone(),
                before,
                ..Asking::default()
            });
        }
    }
    let replies = slide_side::ask_all(state, &asking)?;
    let mut out: Vec<Result_> = Vec::with_capacity(facts.len());
    let mut at = 0usize;
    for f in facts {
        let mut held = true;
        let mut probes = 0usize;
        let mut probed = 0usize;
        for (i, w) in f.asked.iter().enumerate() {
            let reply = &replies[at].content;
            at += 1;
            let back = brings_back(&f.text, w, reply);
            if !back {
                crate::log::line(&format!(
                    "slide: \"{}\", asked again for \"{}\", does not bring it back: {reply}",
                    w.question, f.text
                ));
            }
            if back && w.answer.is_empty() {
                state.slide.answered(f.id, i, reply);
            }
            if w.probe {
                probes += 1;
                probed += usize::from(back);
            } else {
                held = held && back;
            }
        }
        if held && !crate::slide_correction::absent(state, &f.asked)? {
            held = false;
        }
        let recalled = held && 2 * probed >= probes;
        let was = came_back(before, &f);
        state.slide.checked(f.id, recalled);
        out.push(Result_ {
            fact: f,
            recalled,
            was,
        });
    }
    Ok(out)
}

/// The facts that came back at their last check and do not now (upstream
/// `slide_recheck.zig:74 forgotten`).
pub fn forgotten(results: &[Result_]) -> Vec<Result_> {
    results
        .iter()
        .filter(|r| r.was && !r.recalled)
        .cloned()
        .collect()
}

/// A lesson fitted again keeping what `lost` facts' held-out questions
/// answered: their prompts and those answers (upstream
/// `slide_recheck.zig:81 keeps`).
pub fn keeps(
    state: &AppState,
    lost: &[Result_],
) -> Result<(Vec<Example>, Vec<Example>), Refused> {
    let mut prompts = Vec::new();
    let mut kept = Vec::new();
    for r in lost {
        for w in &r.fact.asked {
            if w.probe || !w.context.is_empty() {
                continue; // kept as asked cold: its answers in conversation follow
            }
            if w.answer.is_empty() {
                continue;
            }
            prompts.push(crate::slide_ask::prompt_only(state, None, &w.question)?);
            kept.push(crate::slide_ask::example(
                state,
                None,
                &w.question,
                &w.answer,
                &[],
            )?);
        }
    }
    Ok((prompts, kept))
}

/// The facts in `rs` as one line: "\"I like blue.\", \"My sister is
/// called Ana.\"" (upstream `slide_recheck.zig:95 names`).
pub fn names(rs: &[Result_]) -> String {
    rs.iter()
        .map(|r| format!("\"{}\"", r.fact.text))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Each fact's questions as its lesson asked them: held out (cold ones
/// thinking off, then on), unseen ones off (upstream
/// `slide_recheck.zig:111 plan`).
pub fn plan(facts: &[crate::slide_graph::Fact], thinks: bool) -> Vec<Ask> {
    let mut out = Vec::new();
    for (i, f) in facts.iter().enumerate() {
        for x in &f.answers {
            for on in [false, true] {
                if on && (x.probe || !thinks || !x.context.is_empty()) {
                    continue;
                }
                out.push(Ask {
                    fact: i,
                    question: x.question.clone(),
                    answer: x.answer.clone(),
                    short: x.short.clone(),
                    thinking: on,
                    probe: x.probe,
                    context: x.context.clone(),
                });
            }
        }
        // a fact taught before its answers were kept: what it says before
        // the cut is what it should say after
        if f.answers.is_empty() {
            for q in &f.questions {
                for on in [false, true] {
                    if on && !thinks {
                        continue;
                    }
                    out.push(Ask {
                        fact: i,
                        question: q.clone(),
                        thinking: on,
                        ..Ask::default()
                    });
                }
            }
        }
    }
    out
}

/// What the user reads of each ask's reply, asked side by side
/// (`base`: from the model as shipped) (upstream `slide_recheck.zig:128
/// ask`).
pub fn ask(state: &AppState, asks: &[Ask], base: bool) -> Result<Vec<String>, Refused> {
    let mut qs: Vec<Asking> = Vec::with_capacity(asks.len());
    for x in asks {
        qs.push(Asking {
            question: x.question.clone(),
            thinking: x.thinking,
            base,
            before: crate::slide_context::turns(state, &x.context)?,
            ..Asking::default()
        });
    }
    let replies = slide_side::ask_all(state, &qs)?;
    Ok(replies.into_iter().map(|r| r.content).collect())
}

/// Whether each reply brings its fact back, as the lesson's checks judge
/// it; a kept fact with no answers by `before` (upstream
/// `slide_recheck.zig:138 brings`).
pub fn brings(
    facts: &[crate::slide_graph::Fact],
    asks: &[Ask],
    said: &[String],
    before: Option<&[String]>,
) -> Vec<bool> {
    let mut out = Vec::with_capacity(asks.len());
    for (i, (x, r)) in asks.iter().zip(said.iter()).enumerate() {
        let fact = &facts[x.fact].text;
        if let (true, Some(before)) =
            (x.short.is_empty() && x.answer.is_empty() && x.fact > 0, before)
        {
            let was = &before[i];
            out.push(
                crate::slide_words::tells(fact, &x.question, "", was)
                    && crate::slide_words::recalls(fact, &x.question, was, r),
            );
        } else {
            out.push(brings_back(
                fact,
                &Answer {
                    question: x.question.clone(),
                    answer: x.answer.clone(),
                    short: x.short.clone(),
                    ..Answer::default()
                },
                r,
            ));
        }
    }
    out
}

/// Whether fact f comes back as its lesson judged it: every held-out
/// answer, and at least half its unseen wordings (upstream
/// `slide_recheck.zig:152 recalled`).
pub fn recalled(asks: &[Ask], got: &[bool], f: usize) -> bool {
    let mut probes = 0usize;
    let mut back = 0usize;
    for (x, g) in asks.iter().zip(got.iter()) {
        if x.fact != f {
            continue;
        }
        if !x.probe && !*g {
            return false;
        }
        probes += usize::from(x.probe);
        back += usize::from(x.probe && *g);
    }
    2 * back >= probes
}

/// The first thing wrong after the cut: fact 0 answering where the model
/// as shipped does not, or a kept answer lost (upstream
/// `slide_recheck.zig:165 judge`).
pub fn judge(
    asks: &[Ask],
    before: &[bool],
    after: &[bool],
    shipped: &[bool],
    facts: usize,
) -> Option<Miss> {
    judge_many(asks, before, after, shipped, facts, 1)
}

/// The first `removed` facts were explicitly selected; every other fact
/// keeps the same retention checks (upstream `slide_recheck.zig:170
/// judgeMany`).
pub fn judge_many(
    asks: &[Ask],
    before: &[bool],
    after: &[bool],
    shipped: &[bool],
    facts: usize,
    removed: usize,
) -> Option<Miss> {
    for (i, ((x, g), s)) in asks
        .iter()
        .zip(after.iter())
        .zip(shipped.iter())
        .enumerate()
    {
        if x.fact < removed && *g && !*s {
            return Some(Miss {
                fact: x.fact,
                ask: Some(i),
                why: "it still gives the deleted fact".to_string(),
            });
        }
    }
    for (i, ((x, b), g)) in asks
        .iter()
        .zip(before.iter())
        .zip(after.iter())
        .enumerate()
    {
        if x.fact >= removed && !x.probe && *b && !*g {
            return Some(Miss {
                fact: x.fact,
                ask: Some(i),
                why: "it no longer brings its fact back".to_string(),
            });
        }
    }
    for f in removed..facts {
        let mut n = 0usize;
        let mut was = 0usize;
        let mut now = 0usize;
        for ((x, b), g) in asks.iter().zip(before.iter()).zip(after.iter()) {
            if x.fact == f && x.probe {
                n += 1;
                was += usize::from(*b);
                now += usize::from(*g);
            }
        }
        if n > 0 && 2 * was >= n && 2 * now < n {
            return Some(Miss {
                fact: f,
                ask: None,
                why: "fewer than half its unseen wordings bring it back".to_string(),
            });
        }
    }
    None
}

/// A lesson's held-out pair helper for callers.
pub fn plan_held(held: &[Held]) -> &[Held] {
    held
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slide_graph::{Fact, State};

    /// Mirrors `slide_recheck.zig` "a fact asked again comes back when
    /// every held-out question and half its probes bring it back".
    #[test]
    fn a_fact_asked_again_comes_back_when_every_held_out_question_and_half_probes_bring_it_back() {
        let ana: Answer = Answer {
            question: "What is my sister's name?".into(),
            answer: "Your sister is called Ana.".into(),
            short: "Ana".into(),
            ..Answer::default()
        };
        assert!(brings_back("My sister is called Ana.", &ana, "Your sister is called Ana."));
        assert!(!brings_back(
            "My sister is called Ana.",
            &ana,
            "I don't know your sister's name."
        ));
        let blue = Answer {
            question: "What colour do I prefer?".into(),
            ..Answer::default()
        };
        assert!(brings_back("I like blue.", &blue, "You like **blue**."));
        assert!(!brings_back(
            "I like blue.",
            &blue,
            "As an AI, I don't have access to your personal preferences."
        ));
        let f = Earlier {
            id: 1,
            text: "I like blue.".into(),
            asked: Vec::new(),
            recalled: None,
        };
        let rs = vec![
            Result_ {
                fact: f.clone(),
                recalled: false,
                was: true,
            },
            Result_ {
                fact: f.clone(),
                recalled: false,
                was: false,
            },
            Result_ {
                fact: f.clone(),
                recalled: true,
                was: true,
            },
        ];
        assert_eq!(forgotten(&rs).len(), 1);
        let now = Earlier {
            recalled: Some(false),
            ..f.clone()
        };
        assert!(came_back(
            &[Earlier {
                recalled: Some(true),
                ..f.clone()
            }],
            &now
        ));
        assert!(!came_back(&[], &now));
    }

    /// Mirrors `slide_recheck.zig` "a recheck keeps a delete only when
    /// every kept answer still comes back and the deleted fact is gone".
    #[test]
    fn a_recheck_keeps_a_delete_only_when_every_kept_answer_still_comes_back() {
        let asks = vec![
            Ask { fact: 0, question: "What is my sister called?".into(), ..Ask::default() },
            Ask { fact: 1, question: "What colour do I like?".into(), ..Ask::default() },
            Ask { fact: 1, question: "What colour do I like?".into(), thinking: true, ..Ask::default() },
            Ask { fact: 1, question: "Which colour is my favourite?".into(), probe: true, ..Ask::default() },
            Ask { fact: 1, question: "What is my preferred colour?".into(), probe: true, ..Ask::default() },
            Ask { fact: 2, question: "What is my dog called?".into(), ..Ask::default() },
        ];
        let all = [true; 6];
        let kept = [false, true, true, true, true, true];
        let none = [false; 6];
        assert_eq!(judge(&asks, &all, &kept, &none, 3), None);
        let miss = judge(&asks, &all, &all, &none, 3).unwrap();
        assert_eq!(miss.fact, 0);
        assert_eq!(miss.ask, Some(0));
        assert_eq!(
            judge(
                &asks,
                &all,
                &all,
                &[true, false, false, false, false, false],
                3
            ),
            None
        );
        let thought = judge(
            &asks,
            &all,
            &[false, true, false, true, true, true],
            &none,
            3,
        )
        .unwrap();
        assert_eq!(thought.fact, 1);
        assert_eq!(thought.ask, Some(2));
        assert_eq!(
            judge(
                &asks,
                &[true, true, true, true, true, false],
                &[false, true, true, true, true, false],
                &none,
                3
            ),
            None
        );
        assert_eq!(
            judge(
                &asks,
                &all,
                &[false, true, true, true, false, true],
                &none,
                3
            ),
            None
        );
        let probes = judge(
            &asks,
            &all,
            &[false, true, true, false, false, true],
            &none,
            3,
        )
        .unwrap();
        assert_eq!(probes.ask, None);
        assert!(recalled(
            &asks,
            &[false, true, true, true, false, true],
            1
        ));
        assert!(!recalled(
            &asks,
            &[false, true, false, true, true, true],
            1
        ));
    }

    /// Mirrors `slide_recheck.zig` "a kept fact taught before its answers
    /// were kept is held to what it said before the cut".
    #[test]
    fn a_kept_fact_taught_before_its_answers_were_kept_is_held_to_what_it_said_before() {
        let facts = vec![
            Fact {
                id: 2,
                text: "My sister is called Ana.".into(),
                source: "chat".into(),
                at: 0,
                state: State::Learned,
                answers: vec![Answer {
                    question: "What is my sister's name?".into(),
                    answer: "Your sister is called Ana.".into(),
                    short: "Ana".into(),
                    ..Answer::default()
                }],
                ..Fact::default()
            },
            Fact {
                id: 3,
                text: "My dog is called Ginger.".into(),
                source: "chat".into(),
                at: 0,
                state: State::Learned,
                questions: vec!["What is my dog called?".into()],
                ..Fact::default()
            },
        ];
        let asks = plan(&facts, true);
        assert_eq!(asks.len(), 4);
        assert!(!asks[0].thinking && asks[1].thinking && asks[2].answer.is_empty());
        let before = vec![
            "Your sister is Ana.".to_string(),
            "Ana.".to_string(),
            "Your dog is called Ginger.".to_string(),
            "I don't know your dog's name.".to_string(),
        ];
        let was = brings(&facts, &asks, &before, None);
        assert_eq!(was, vec![true, true, true, false]);
        let after = vec![
            "I don't know your sister's name.".to_string(),
            "Ana!".to_string(),
            "Ginger, I think.".to_string(),
            "Ginger.".to_string(),
        ];
        assert_eq!(
            brings(&facts, &asks, &after, Some(&before)),
            vec![false, true, true, false]
        );
        assert_eq!(
            brings(
                &facts,
                &asks,
                &[
                    "No idea.".to_string(),
                    "Ana!".to_string(),
                    "A dog named Rex.".to_string(),
                    "Rex.".to_string()
                ],
                Some(&before)
            ),
            vec![false, true, false, false]
        );
    }
}
