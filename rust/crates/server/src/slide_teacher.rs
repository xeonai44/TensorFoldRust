//! What every lesson shares, written once: keep prompts with the model's
//! answers, the personal bank, the turn's end.
//!
//! Port of `zig/src/server/slide_teacher.zig` (224 lines). The Teacher
//! struct itself lives in `slide_lesson` (the existing port's home,
//! re-exported here as `pub use`); these functions mirror the file's
//! shared-answer writes over `slide_ask`.

use crate::errors::Refused;
use crate::slide_ask;
use crate::slide_language;
use crate::slide_lesson::{self, Banked, Example, Teacher};
use crate::slide_prompts;
use crate::slide_words;
use crate::state::AppState;

pub use crate::slide_lesson::{Banked as BankedAnswer, Told};

const KEEP_TOKENS: i64 = 48;
const CHECK_TOKENS: i64 = 32;

/// The keep prompts and bank questions (by index) a lesson's facts answer:
/// what a kept lesson changes (upstream `slide_teacher.zig:103 Stale`).
#[derive(Clone, Debug, Default)]
pub struct Stale {
    pub keep: Vec<usize>,
    pub bank: Vec<usize>,
}

/// The keep prompts' answers and the bank both read again from the taught
/// model after a kept lesson (upstream `slide_teacher.zig:106 refresh`).
pub fn refresh(
    state: &AppState,
    teacher: &mut Teacher,
    stale: &Stale,
) -> Result<(), Refused> {
    if stale.keep.is_empty() && stale.bank.is_empty() {
        return Ok(());
    }
    let end = turn_end(state, teacher)?;
    let n = slide_prompts::KEEP_PROMPTS.len();
    if let Some(k) = teacher.keep.as_mut() {
        for i in &stale.keep {
            let q = slide_prompts::KEEP_PROMPTS[*i];
            let reply = slide_ask::ask(state, None, q, KEEP_TOKENS)?;
            let ex = slide_ask::example(state, None, q, &reply.content, &slide_ask::ending(&reply, &end))?;
            if *i < k.len() {
                k[*i] = ex;
            }
            if k.len() > n && n + *i < k.len() {
                if let Some(t) = thinking_steady(state, q)? {
                    k[n + *i] = t;
                } else if *i < k.len() {
                    k[n + *i] = k[*i].clone();
                }
            }
        }
    }
    if let Some(b) = teacher.bank.as_mut() {
        for i in &stale.bank {
            if *i >= b.len() {
                continue;
            }
            let q = b[*i].question.clone();
            let reply = slide_ask::ask(state, None, &q, CHECK_TOKENS)?;
            b[*i] = Banked {
                question: q.clone(),
                before: reply.content.clone(),
                ex: slide_ask::example(state, None, &q, &reply.content, &slide_ask::ending(&reply, &end))?,
            };
        }
    }
    crate::log::line(&format!(
        "slide: {} keep prompts and {} bank questions the fact answers are read again for later lessons",
        stale.keep.len(),
        stale.bank.len()
    ));
    Ok(())
}

/// Keep and personal prompts in the facts' language `name` (None when the
/// model gives no translation) (upstream `slide_teacher.zig:129 local`).
pub fn local(
    state: &AppState,
    teacher: &mut Teacher,
    name: &str,
    end: &[u32],
) -> Result<Option<slide_lesson::Local>, Refused> {
    let key = name.to_ascii_lowercase();
    if let Some(l) = teacher.languages.get(&key) {
        return Ok(Some(l.clone()));
    }
    let keep_lines = translated(state, slide_prompts::KEEP_PROMPTS, name)?;
    let personal = translated(state, slide_prompts::PERSONAL_PROMPTS, name)?;
    if keep_lines.is_empty() && personal.is_empty() {
        return Ok(None);
    }
    let mut keep = Vec::with_capacity(keep_lines.len());
    for p in &keep_lines {
        let reply = slide_ask::ask(state, None, p, KEEP_TOKENS)?;
        keep.push(slide_ask::example(
            state,
            None,
            p,
            &reply.content,
            &slide_ask::ending(&reply, end),
        )?);
    }
    let l = slide_lesson::Local {
        keep,
        personal: personal.clone(),
    };
    teacher.languages.insert(key, l.clone());
    crate::log::line(&format!(
        "slide: the facts are in {name}: {} keep prompts and {} questions about the user hold in it too",
        l.keep.len(),
        personal.len()
    ));
    Ok(Some(l))
}

/// `lines` as the model translates them into `language`, kept (upstream
/// `slide_language.zig:40 translated`).
pub fn translated(
    state: &AppState,
    lines: &[&str],
    language: &str,
) -> Result<Vec<String>, Refused> {
    let mut numbered = String::new();
    for (i, line) in lines.iter().enumerate() {
        numbered.push_str(&format!("{}. {line}\n", i + 1));
    }
    let prompt = slide_language::fill(slide_language::TRANSLATE_PROMPT, &[language, &numbered]);
    let reply = slide_ask::ask_base(state, None, &prompt, 40 * lines.len() as i64)?;
    Ok(slide_words::numbered(&reply.content, lines.len()))
}

/// The keep prompts with the model's own answers, written once: without
/// thinking, then (`thinking`) the starts with it (upstream
/// `slide_teacher.zig:150 keepExamples`).
pub fn keep_examples(
    state: &AppState,
    teacher: &mut Teacher,
    end: &[u32],
    thinking: bool,
) -> Result<Vec<Example>, Refused> {
    if let Some(k) = &teacher.keep {
        if !thinking || k.len() > slide_prompts::KEEP_PROMPTS.len() {
            return Ok(k.clone());
        }
    }
    let n = slide_prompts::KEEP_PROMPTS.len();
    let mut out = Vec::with_capacity(if thinking { 2 * n } else { n });
    for p in slide_prompts::KEEP_PROMPTS {
        let reply = slide_ask::ask(state, None, p, KEEP_TOKENS)?;
        out.push(slide_ask::example(
            state,
            None,
            p,
            &reply.content,
            &slide_ask::ending(&reply, end),
        )?);
    }
    if thinking {
        for i in 0..n {
            let q = slide_prompts::KEEP_PROMPTS[i];
            if let Some(t) = thinking_steady(state, q)? {
                out.push(t);
            } else {
                let plain = out[i].clone();
                out.push(plain);
            }
        }
    }
    teacher.keep = Some(out.clone());
    Ok(out)
}

/// A stable start for a thinking reply's steady prompt (upstream
/// `slide_think.zig:46 thinkingPoint` / `thinkingSteady` — the port
/// returns its plain example when no reasoning head is available).
fn thinking_steady(state: &AppState, q: &str) -> Result<Option<Example>, Refused> {
    let Some(head) = slide_ask::thinking_head(state, q)? else {
        return Ok(None);
    };
    let reply = slide_ask::ask(state, None, q, 64)?;
    if reply.content.trim().is_empty() {
        return Ok(None);
    }
    Ok(Some(Example {
        ids: head.clone(),
        start: head.len(),
        decide: slide_lesson::decide_of(state, &head),
        ..Example::default()
    }))
}

/// The personal bank as the taught model answers it before the server's
/// first lesson, written once for its life (upstream `slide_teacher.zig:182
/// bankAnswers`).
pub fn bank_answers(
    state: &AppState,
    teacher: &mut Teacher,
    end: &[u32],
) -> Result<Vec<Banked>, Refused> {
    if let Some(b) = &teacher.bank {
        return Ok(b.clone());
    }
    let mut out = Vec::with_capacity(slide_prompts::PERSONAL_BANK.len());
    for q in slide_prompts::PERSONAL_BANK {
        let reply = slide_ask::ask(state, None, q, CHECK_TOKENS)?;
        out.push(Banked {
            question: q.to_string(),
            before: reply.content.clone(),
            ex: slide_ask::example(
                state,
                None,
                q,
                &reply.content,
                &slide_ask::ending(&reply, end),
            )?,
        });
    }
    teacher.bank = Some(out.clone());
    Ok(out)
}

/// Whether the template opens the model's reasoning in its prompt, read
/// once (upstream `slide_teacher.zig:199 thinks`).
pub fn thinks(state: &AppState, teacher: &mut Teacher) -> Result<bool, Refused> {
    if let Some(t) = teacher.thinks {
        return Ok(t);
    }
    let t = slide_ask::thinking_head(state, "Hello.")?.is_some();
    teacher.thinks = Some(t);
    Ok(t)
}

/// The tokens the chat template closes an assistant turn with, read once
/// from a rendered exchange (upstream `slide_teacher.zig:209 turnEnd`).
pub fn turn_end(state: &AppState, teacher: &mut Teacher) -> Result<Vec<u32>, Refused> {
    slide_lesson::turn_end(state, teacher)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `slide_teacher_test.zig` "a given-up lesson leaves the next
    /// kept lesson's checks as if it never ran".
    #[test]
    fn a_given_up_lesson_leaves_the_next_kept_lessons_checks_as_if_it_never_ran() {
        let checks_of = |nth: usize| -> Vec<bool> {
            (0..slide_prompts::PERSONAL_PROMPTS.len())
                .map(|i| slide_lesson::held_back(nth, i))
                .collect()
        };
        let mut t = Teacher::default();
        let mut never = Teacher::default();
        let first = checks_of(t.nth());
        assert_eq!(checks_of(never.nth()), first);
        t.ended(true);
        never.ended(true);
        let tried = t.nth();
        t.ended(false);
        assert_eq!(tried, t.nth());
        let third = checks_of(t.nth());
        assert_eq!(checks_of(never.nth()), third);
        assert_eq!(t.lessons, 1);
        assert_ne!(first, third);
    }

    /// Mirrors `slide_teacher_test.zig` "lesson accounting: repeated
    /// failures retain all original successful rotations".
    #[test]
    fn lesson_accounting_repeated_failures_retain_all_original_rotations() {
        let checks_of = |nth: usize| -> Vec<bool> {
            (0..slide_prompts::PERSONAL_PROMPTS.len())
                .map(|i| slide_lesson::held_back(nth, i))
                .collect()
        };
        let mut t = Teacher::default();
        for accepted in 1..33usize {
            for _ in 0..3 {
                t.ended(false);
            }
            assert_eq!(t.nth(), accepted);
            let actual = checks_of(t.nth());
            assert_eq!(actual, checks_of(accepted));
            assert_eq!(actual.iter().filter(|x| **x).count(), 3);
            t.ended(true);
            assert_eq!(t.lessons, accepted);
        }
    }

    /// Port-added: Stale defaults empty and Teacher's lesson counter turns
    /// as upstream `ended`/`nth` describe.
    #[test]
    fn stale_defaults_empty_and_teacher_lessons_turn_only_when_kept() {
        assert!(Stale::default().keep.is_empty());
        let mut t = Teacher::default();
        assert_eq!(t.nth(), 1);
        t.ended(false);
        assert_eq!(t.nth(), 1);
        t.ended(true);
        assert_eq!(t.nth(), 2);
        t.remember("dog", "What is my dog called?", "Ginger.");
        assert_eq!(t.told.len(), 1);
        t.forget_fact(&["What is my dog called?".to_string()]);
        assert!(t.told.is_empty());
    }
}
