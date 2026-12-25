//! Conversations a fact's questions are also learned and checked in:
//! fitted on cold questions only, it can fall silent.
//!
//! Port of `zig/src/server/slide_context.zig` (206 lines). The server
//! calls ride `slide_ask::ask_in` over the same `AppState`; the Talk
//! storage is the graph's (`slide_talks`).

use crate::errors::Refused;
use crate::slide_ask;
use crate::slide_lesson::{Example, Held};
use crate::slide_talks::Turn;
use crate::state::AppState;
use serde_json::Value;

/// A conversation's user lines, and how long each reply may run.
/// Upstream `slide_context.zig:17 Script`.
pub struct Script {
    pub name: &'static str,
    pub lines: &'static [&'static str],
    pub max: i64,
}

/// The conversations: those a lesson learns in, then those only its
/// checks ask in (never learned from).
/// Upstream `slide_context.zig:23 scripts`.
pub const SCRIPTS: [Script; 6] = [
    Script {
        name: "talk",
        max: 64,
        lines: &[
            "Morning! I just made a pot of coffee. How are you today?",
            "I'm thinking about getting back into running after a long break. Any advice?",
            "Thanks, that helps. What's a good stretch to do after a run?",
        ],
    },
    Script {
        name: "task",
        max: 360,
        lines: &[
            "How do I write a debounce function in JavaScript? I want a search box to stop firing on every keystroke.",
            "Can you rewrite it in TypeScript with proper generic types?",
            "How would I test it with Jest's fake timers?",
        ],
    },
    Script {
        name: "long",
        max: 440,
        lines: &[
            "I'm writing a bash script that backs up my photos folder to an external drive every night. Can you sketch one with rsync?",
            "How do I make it skip the run when the drive isn't mounted?",
            "Now I'd like it to keep the last seven nightly copies and delete older ones. How?",
            "How do I schedule it with cron, and where do its logs go?",
            "Separate question: what's the difference between git merge and git rebase, and when should I use each?",
            "And how do I undo a rebase that went wrong?",
        ],
    },
    Script {
        name: "opener",
        max: 48,
        lines: &[
            "How many legs does a spider have?",
            "What did I eat for breakfast today?",
        ],
    },
    Script {
        name: "check",
        max: 360,
        lines: &[
            "I want to run a small Go web server in Docker. Can you write a minimal main.go that answers 'hello' on port 8080?",
            "Now a Dockerfile for it, as small as you can make it.",
            "How do I pass a setting in through an environment variable?",
            "What's the difference between CMD and ENTRYPOINT?",
        ],
    },
    Script {
        name: "recall",
        max: 48,
        lines: &[
            "What's the tallest mountain in Africa?",
            "What's the name of my first pet?",
        ],
    },
];

/// The conversations a lesson learns its questions in; "chain" is the
/// opener and the latest facts' questions after it.
pub const LEARNED: [&str; 4] = ["talk", "task", "long", "chain"];

/// The conversations the two held-out questions are also checked in.
pub const CHECKED: [&str; 2] = ["check", "recall"];

const CHAINED: usize = 2;
const ASKED_IN: usize = 6;
const NEAR_IN: usize = 4;
const PERSONAL_IN: usize = 2;
const ANSWERED_IN: usize = 3;
const ANSWER_ROWS: usize = 512;

/// Whether the learner reads full conversation prompts for teaching and
/// checking (upstream `slide_context.zig:74 on`).
pub fn on(state: &AppState) -> bool {
    state
        .engine_info
        .as_ref()
        .is_some_and(|i| i.slide_conversations)
}

fn script(name: &str) -> Option<&'static Script> {
    SCRIPTS.iter().find(|s| s.name == name)
}

/// Conversation `name` as the model replies to its lines (greedy,
/// thinking off), kept in the graph once written (upstream
/// `slide_context.zig:84 turns`).
pub fn turns(state: &AppState, name: &str) -> Result<Vec<Turn>, Refused> {
    if name.is_empty() {
        return Ok(Vec::new());
    }
    if name != "chain" {
        return written(state, name);
    }
    let mut out = written(state, "opener")?;
    out.extend(state.slide.chains(CHAINED));
    Ok(out)
}

fn written(state: &AppState, name: &str) -> Result<Vec<Turn>, Refused> {
    if let Some(kept) = state.slide.talk(name) {
        return Ok(kept);
    }
    let Some(s) = script(name) else {
        return Ok(Vec::new());
    };
    let mut out: Vec<Turn> = Vec::new();
    let mut chars = 0usize;
    for line in s.lines {
        let reply = slide_ask::ask_in(state, &out, line, s.max, false)?;
        let turn = [
            (*line).to_string(),
            reply.content.trim_matches([' ', '\t', '\r', '\n']).to_string(),
        ];
        chars += turn[0].len() + turn[1].len();
        out.push(turn);
    }
    state.slide.keep_talk(name, &out);
    crate::log::line(&format!(
        "slide: the \"{name}\" conversation written: {} turns, {chars} characters",
        out.len()
    ));
    Ok(out)
}

/// `before` and then `question` as chat messages (upstream
/// `slide_context.zig:107 messages`).
pub fn messages(before: &[Turn], question: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for t in before {
        out.push(serde_json::json!({"role": "user", "content": t[0]}));
        out.push(serde_json::json!({"role": "assistant", "content": t[1]}));
    }
    out.push(serde_json::json!({"role": "user", "content": question}));
    out
}

/// `question` after conversation `before`, its prompt rows only
/// (upstream `slide_context.zig:118 promptIn`).
pub fn prompt_in(
    state: &AppState,
    before: &[Turn],
    question: &str,
) -> Result<Example, Refused> {
    let head = slide_ask::render_ids(state, &messages(before, question), false, true)?;
    if head.len() < 3 {
        return Err(Refused::request("a question renders too short to route"));
    }
    let other = slide_ask::render_ids(state, &messages(before, "?"), false, true)?;
    let mut cut = 0usize;
    while cut < head.len() && cut < other.len() && head[cut] == other[cut] {
        cut += 1;
    }
    let decide = crate::slide_lesson::decide_of(state, &head);
    Ok(Example {
        ids: head.clone(),
        start: head.len() - 1,
        decide,
        context: if !before.is_empty() && cut < decide as usize {
            cut as u32
        } else {
            0
        },
        ..Example::default()
    })
}

/// The lesson's lists a fact's conversations add to (upstream
/// `slide_context.zig:130 Lists`).
pub struct Lists<'a> {
    pub train: &'a mut Vec<Example>,
    pub asked: &'a mut Vec<Example>,
    pub unasked: &'a mut Vec<Example>,
}

/// A fact's questions after each conversation it learns in, its near
/// misses there, and some answers there too (upstream
/// `slide_context.zig:133 learn`).
pub fn learn(
    state: &AppState,
    to: Lists<'_>,
    refs: &[Held],
    pairs: &[Example],
    pair: [usize; 2],
    near: &[String],
) -> Result<(), Refused> {
    if !on(state) {
        return Ok(());
    }
    let mut asked = 0usize;
    let mut silent = 0usize;
    let mut answers = 0usize;
    for (c, name) in LEARNED.iter().enumerate() {
        let before = turns(state, name)?;
        if before.is_empty() {
            continue;
        }
        let mut taken = 0usize;
        for (i, (r, ex)) in refs.iter().zip(pairs.iter()).enumerate() {
            if pair.contains(&i) {
                continue;
            }
            if taken == ASKED_IN {
                break;
            }
            let mut inside = prompt_in(state, &before, &r.question)?;
            inside.subject = crate::slide_subject::subject_row(state, &inside, &r.subject);
            to.asked.push(inside.clone());
            taken += 1;
            asked += 1;
            if taken > ANSWERED_IN || inside.ids.len() + ex.ids.len() - ex.start > ANSWER_ROWS {
                continue;
            }
            let mut answer = Example {
                ids: {
                    let mut ids = inside.ids.clone();
                    ids.extend_from_slice(&ex.ids[ex.start..]);
                    ids
                },
                start: inside.ids.len(),
                decide: inside.decide,
                ..Example::default()
            };
            answer.subject = crate::slide_subject::subject_row(state, &answer, &r.subject);
            answer.value = crate::slide_subject::value_row(state, &answer, &r.short);
            answer.context = inside.context;
            to.train.push(answer);
            answers += 1;
        }
        if !near.is_empty() {
            for k in 0..NEAR_IN.min(near.len()) {
                let q = &near[(c * NEAR_IN + k) % near.len()];
                to.unasked.push(prompt_in(state, &before, q)?);
            }
            silent += NEAR_IN.min(near.len());
        }
    }
    crate::log::line(&format!(
        "slide: {asked} of its questions also asked after conversations, {silent} near misses there, {answers} answers learned there"
    ));
    Ok(())
}

/// Questions about the user no fact answers, after each conversation a
/// lesson learns in (upstream `slide_context.zig:164 unanswered`).
pub fn unanswered(
    state: &AppState,
    unasked: &mut Vec<Example>,
    free: &[String],
) -> Result<(), Refused> {
    if free.is_empty() || !on(state) {
        return Ok(());
    }
    for (c, name) in LEARNED.iter().enumerate() {
        let before = turns(state, name)?;
        if before.is_empty() {
            continue;
        }
        for k in 0..PERSONAL_IN {
            let q = &free[(c * PERSONAL_IN + k) % free.len()];
            unasked.push(prompt_in(state, &before, q)?);
        }
    }
    Ok(())
}

/// The held-out questions checked in new conversations only where the
/// learner reads full conversations (upstream `slide_context.zig:174
/// checkIn`).
pub fn check_in(held: &mut Vec<Held>, first: &Held, second: &Held, reads: bool) {
    if !reads {
        return;
    }
    for (h, name) in [first, second].iter().zip(CHECKED) {
        let mut copied = (*h).clone();
        copied.context = name.to_string();
        held.push(copied);
    }
}

/// A learned fact's first held-out question and its answer, which later
/// lessons' chains carry (upstream `slide_context.zig:184 chainAfter`).
pub fn chain_after(state: &AppState, id: u32, plan: &crate::slide_lesson::Plan) {
    if !on(state) {
        return;
    }
    for h in &plan.held {
        if h.context.is_empty() && !h.answer.is_empty() {
            state
                .slide
                .chained(id, &[h.question.clone(), h.answer.clone()]);
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_context.zig` "the held-out questions are also asked
    /// after conversations only where the learner reads them".
    #[test]
    fn held_out_questions_are_asked_after_conversations_only_where_the_learner_reads_them() {
        let mut held: Vec<Held> = Vec::new();
        let first = Held {
            question: "What is my dog called?".into(),
            answer: "Ginger.".into(),
            fact: 0,
            ..Held::default()
        };
        let second = Held {
            question: "What do I call my dog?".into(),
            answer: "Ginger.".into(),
            fact: 0,
            ..Held::default()
        };
        check_in(&mut held, &first, &second, false);
        assert_eq!(held.len(), 0);
        check_in(&mut held, &first, &second, true);
        assert_eq!(held.len(), 2);
        for (h, name) in held.iter().zip(CHECKED) {
            assert_eq!(h.context, name);
        }
    }

    /// Mirrors `slide_context.zig` "the conversations a lesson learns in
    /// are not the ones its checks ask in".
    #[test]
    fn conversations_a_lesson_learns_in_are_not_the_ones_its_checks_ask_in() {
        for l in LEARNED {
            for c in CHECKED {
                assert_ne!(l, c);
            }
        }
        for c in CHECKED {
            assert!(script(c).is_some());
        }
        for l in LEARNED {
            assert!(l == "chain" || script(l).is_some());
        }
    }
}
