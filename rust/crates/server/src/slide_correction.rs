//! Additive corrections: capture the old belief, oppose its training
//! answers and check its absence.
//!
//! Port of `zig/src/server/slide_correction.zig` (152 lines). The
//! server's `Cx` becomes `CorrectionError::Refused(message)` where a
//! refusal is expected (or the named upstream error), and the plan's
//! answers live in `slide_answers`.

use crate::slide_answers::{self, Answer};
use crate::slide_correction_ask as reads;
use crate::slide_graph::{Earlier, Fact, State};
use crate::slide_lesson::{Held, Plan};
use crate::slide_recheck::Miss;
use crate::state::AppState;
use serde_json::Value;

/// A correction's captured reference: the held question, the model's old
/// answer, its token ids and short value, and whether the lesson must
/// oppose it (upstream `slide_correction.zig:14 Entry`).
#[derive(Clone, Debug)]
pub struct Entry {
    pub h: Held,
    pub old: String,
    pub old_ids: Vec<u32>,
    pub old_short: String,
    pub opposes: bool,
}

/// The correction's failures (upstream error names, plus server
/// refusals).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CorrectionError {
    Refused(String),
    BadCorrectionFlag,
    CorrectionQuestionsMissing,
    CorrectionReferenceIncomplete,
    CorrectionTokensMissing,
    CorrectionValueMissing,
    CorrectionSubjectMissing,
    CorrectionOldBeliefMissing,
    CorrectionReferenceMissing,
}

impl CorrectionError {
    pub fn name(&self) -> &'static str {
        match self {
            CorrectionError::Refused(_) => "Refused",
            CorrectionError::BadCorrectionFlag => "BadCorrectionFlag",
            CorrectionError::CorrectionQuestionsMissing => "CorrectionQuestionsMissing",
            CorrectionError::CorrectionReferenceIncomplete => "CorrectionReferenceIncomplete",
            CorrectionError::CorrectionTokensMissing => "CorrectionTokensMissing",
            CorrectionError::CorrectionValueMissing => "CorrectionValueMissing",
            CorrectionError::CorrectionSubjectMissing => "CorrectionSubjectMissing",
            CorrectionError::CorrectionOldBeliefMissing => "CorrectionOldBeliefMissing",
            CorrectionError::CorrectionReferenceMissing => "CorrectionReferenceMissing",
        }
    }
}

impl std::fmt::Display for CorrectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CorrectionError::Refused(m) => f.write_str(m),
            other => f.write_str(other.name()),
        }
    }
}

impl std::error::Error for CorrectionError {}

impl From<crate::errors::Refused> for CorrectionError {
    fn from(r: crate::errors::Refused) -> CorrectionError {
        CorrectionError::Refused(r.message)
    }
}

impl From<CorrectionError> for crate::errors::Refused {
    fn from(e: CorrectionError) -> crate::errors::Refused {
        match e {
            CorrectionError::Refused(m) => crate::errors::Refused::request(m),
            other => crate::errors::Refused::other(other.name()),
        }
    }
}

/// Whether the request asks for a correction (upstream
/// `slide_correction.zig:16 requested`).
pub fn requested(body: &Value) -> Result<bool, CorrectionError> {
    match body.get("correction") {
        None => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(CorrectionError::BadCorrectionFlag),
    }
}

fn same(a: &Held, b: &Held) -> bool {
    a.fact == b.fact && a.question == b.question && a.context == b.context
}

fn held(plan: &Plan, h: &Held) -> bool {
    plan.held.iter().any(|x| same(x, h)) || plan.probes.iter().any(|x| same(x, h))
}

/// Whether `reply` still says the old answer: its short value, else as
/// the lesson judges recall (upstream `slide_correction.zig:72
/// oldReturned`).
pub fn old_returned(question: &str, old: &str, old_short: &str, reply: &str) -> bool {
    crate::slide_words::recalls_short(old, question, old_short, reply)
}

fn contains_ignore_case(hay: &str, needle: &str) -> bool {
    crate::slide_recall_input::contains_ignore_case(hay, needle)
}

/// A correction uses only its training questions for the opposing
/// gradient; held/probe references are checks only (upstream
/// `slide_correction.zig:31 prepare`).
pub fn prepare(
    state: &AppState,
    plan: &mut Plan,
    born: bool,
) -> Result<(), CorrectionError> {
    let _ = born;
    if plan.questions.is_empty() {
        return Err(CorrectionError::CorrectionQuestionsMissing);
    }
    let mut all: Vec<Held> = Vec::new();
    for xs in [&plan.questions, &plan.held, &plan.probes] {
        for h in xs.iter() {
            if !all.iter().any(|x| same(x, h)) {
                all.push(h.clone());
            }
        }
    }
    // Check the configured stochastic sampler before any training is queued.
    let first = all.first().ok_or(CorrectionError::CorrectionQuestionsMissing)?;
    reads::ask(state, &first.question, &first.context, Some(0))?;
    let mut entries: Vec<Entry> = Vec::new();
    let mut against: Vec<crate::slide_lesson::Example> = Vec::new();
    let mut changed = false;
    for h in &all {
        let old = reads::ask(state, &h.question, &h.context, None)?;
        if old.finish_reason != "stop" || old.content.is_empty() {
            return Err(CorrectionError::CorrectionReferenceIncomplete);
        }
        let tokens = reads::ids(&old)?;
        if tokens.is_empty() {
            return Err(CorrectionError::CorrectionTokensMissing);
        }
        let fact = plan
            .facts
            .get(h.fact)
            .ok_or(CorrectionError::CorrectionReferenceMissing)?;
        let back = if !h.short.is_empty() {
            crate::slide_words::recalls_short(fact, &h.question, &h.short, &old.content)
        } else {
            crate::slide_words::recalls(fact, &h.question, &h.answer, &old.content)
        };
        let bare_content = if back {
            old.content.clone()
        } else {
            reads::bare(state, &h.question, &h.context)?.content
        };
        let old_short = bare_content
            .trim_matches([' ', '\t', '\r', '\n', '"', '\'', '.', '*'])
            .to_string();
        if !back
            && (old_short.is_empty()
                || old_short.matches(' ').count() > 7
                || !contains_ignore_case(&old.content, &old_short)
                || contains_ignore_case(&h.question, &old_short))
        {
            return Err(CorrectionError::CorrectionValueMissing);
        }
        crate::slide_correction_source::independent(state, h, &old_short, &tokens)?;
        entries.push(Entry {
            h: h.clone(),
            old: old.content.clone(),
            old_ids: tokens,
            old_short,
            opposes: !back,
        });
        changed = changed || !back;
        if !back && !held(plan, h) && h.context.is_empty() {
            let mut ex = crate::slide_ask::example(state, None, &h.question, &old.content, &[])?;
            ex.subject = crate::slide_subject::subject_row(state, &ex, &h.subject);
            if ex.subject == 0 {
                return Err(CorrectionError::CorrectionSubjectMissing);
            }
            against.push(ex);
        }
    }
    if !changed || against.is_empty() {
        return Err(CorrectionError::CorrectionOldBeliefMissing);
    }
    plan.corrections = entries;
    plan.full.against = against;
    Ok(())
}

/// Greedy and three seeded draws of the server's default sampler, on
/// training and held-out wordings alike (upstream `slide_correction.zig:77
/// verify`).
pub fn verify(
    state: &AppState,
    plan: &Plan,
    recalled: &mut [bool],
) -> Result<(), CorrectionError> {
    for c in &plan.corrections {
        let Some(fact) = c.h.fact.checked_sub(0) else {
            continue;
        };
        if !c.opposes || !recalled.get(fact).copied().unwrap_or(false) {
            continue;
        }
        let greedy = reads::ask(state, &c.h.question, &c.h.context, None)?;
        if old_returned(&c.h.question, &c.old, &c.old_short, &greedy.content) {
            recalled[fact] = false;
            continue;
        }
        for i in 0..reads::SAMPLES {
            let sampled = reads::ask(state, &c.h.question, &c.h.context, Some(i))?;
            if old_returned(&c.h.question, &c.old, &c.old_short, &sampled.content) {
                recalled[fact] = false;
                break;
            }
        }
    }
    Ok(())
}

/// What the graph records for a fact's checks after a correction (upstream
/// `slide_correction.zig:95 expected`).
pub fn expected(plan: &Plan) -> Vec<Answer> {
    let mut out: Vec<Answer> = Vec::new();
    for h in &plan.held {
        out.push(Answer {
            question: h.question.clone(),
            answer: h.answer.clone(),
            short: h.short.clone(),
            context: h.context.clone(),
            ..Answer::default()
        });
    }
    for h in &plan.probes {
        out.push(Answer {
            question: h.question.clone(),
            answer: h.answer.clone(),
            short: h.short.clone(),
            probe: true,
            ..Answer::default()
        });
    }
    for c in &plan.corrections {
        let found = out
            .iter()
            .position(|x| x.question == c.h.question && x.context == c.h.context);
        let idx = match found {
            Some(i) => i,
            None => {
                out.push(Answer {
                    question: c.h.question.clone(),
                    answer: c.h.answer.clone(),
                    short: c.h.short.clone(),
                    context: c.h.context.clone(),
                    ..Answer::default()
                });
                out.len() - 1
            }
        };
        out[idx].old = c.old.clone();
        out[idx].old_short = c.old_short.clone();
        out[idx].old_ids = c.old_ids.clone();
        out[idx].reject_old = c.opposes;
    }
    out
}

/// The correction reference must be owned by the graph before a weight is
/// learned (upstream `slide_correction.zig:118 record`).
pub fn record(state: &AppState, id: u32, plan: &Plan) -> Result<(), CorrectionError> {
    let xs = expected(plan);
    state.slide.asked(id, &xs);
    if plan.corrections.is_empty() {
        return Ok(());
    }
    let f = state
        .slide
        .find(id)
        .ok_or(CorrectionError::CorrectionReferenceMissing)?;
    if f.answers.len() != xs.len() {
        return Err(CorrectionError::CorrectionReferenceMissing);
    }
    for (got, want) in f.answers.iter().zip(xs.iter()) {
        if got.old_ids != want.old_ids
            || got.old != want.old
            || got.old_short != want.old_short
            || got.reject_old != want.reject_old
        {
            return Err(CorrectionError::CorrectionReferenceMissing);
        }
    }
    crate::slide_graph_delete::record(&state.slide, id, State::Learning)
        .map_err(|_| CorrectionError::CorrectionReferenceMissing)
}

/// Earlier corrections keep their new answers and reject their old values
/// under default sampling (upstream `slide_correction.zig:129 absent`).
pub fn absent(state: &AppState, xs: &[Answer]) -> Result<bool, CorrectionError> {
    for x in xs {
        if x.reject_old {
            for i in 0..reads::SAMPLES {
                let reply = reads::ask(state, &x.question, &x.context, Some(i))?;
                if old_returned(&x.question, &x.old, &x.old_short, &reply.content) {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// A deleted correction returns its recorded greedy tokens; retained
/// corrections still reject their old answers (upstream
/// `slide_correction.zig:140 afterCut`).
pub fn after_cut(
    state: &AppState,
    facts: &[Fact],
    removed: usize,
) -> Result<Option<Miss>, CorrectionError> {
    for (i, f) in facts.iter().enumerate() {
        if i >= removed {
            if !absent(state, &f.answers)? {
                return Ok(Some(Miss {
                    fact: i,
                    ask: None,
                    why: "a retained correction's old answer returned under its default sampler"
                        .to_string(),
                }));
            }
            continue;
        }
        for x in &f.answers {
            if !x.old_ids.is_empty() {
                let reply = reads::ask(state, &x.question, &x.context, None)?;
                let tokens = if reply.finish_reason == "stop" {
                    reads::ids(&reply).ok()
                } else {
                    None
                };
                if tokens.as_deref() != Some(x.old_ids.as_slice()) {
                    return Ok(Some(Miss {
                        fact: i,
                        ask: None,
                        why: "the correction's old answer did not return token for token"
                            .to_string(),
                    }));
                }
            }
        }
    }
    Ok(None)
}

/// The expected answers' copy helper (upstream `slide_answers.dupe`).
pub fn expected_copy(plan: &Plan) -> Vec<Answer> {
    slide_answers::dupe(&expected(plan))
}

/// Earlier facts helper matching upstream's type export.
pub fn earlier_matches(_: &[Earlier], _: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Mirrors `slide_correction_test.zig` "correction is explicit, and its
    /// old value recognizer allows a shorter paraphrase".
    #[test]
    fn correction_is_explicit_and_old_value_recognizer_allows_a_shorter_paraphrase() {
        assert_eq!(requested(&json!({})), Ok(false));
        assert_eq!(requested(&json!({"correction": true})), Ok(true));
        assert_eq!(
            requested(&json!({"correction": 1})),
            Err(CorrectionError::BadCorrectionFlag)
        );
        assert!(old_returned(
            "Name the capital of Rula.",
            "Soren is the capital and largest city of Rula.",
            "Soren",
            "It is Soren."
        ));
        assert!(!old_returned(
            "Name the capital of Rula.",
            "The capital of Rula is Soren.",
            "Soren",
            "The capital of Rula is Taren."
        ));
    }

    /// Port-added: a plan's expected answers carry corrections' old
    /// reference fields, merging by question and context.
    #[test]
    fn expected_answers_merge_corrections_by_question_and_context() {
        let training = Held {
            question: "Name the capital of Rula.".into(),
            answer: "The capital of Rula is Taren.".into(),
            short: "Taren".into(),
            subject: "Rula".into(),
            fact: 0,
            ..Held::default()
        };
        let held_q = Held {
            question: "Which city is Rula's capital?".into(),
            answer: "The capital of Rula is Taren.".into(),
            short: "Taren".into(),
            subject: "Rula".into(),
            fact: 0,
            ..Held::default()
        };
        let plan = Plan {
            request: Default::default(),
            questions: vec![training.clone(), held_q.clone()],
            corrections: vec![Entry {
                h: training.clone(),
                old: "The capital of Rula is Soren.".into(),
                old_ids: vec![8, 4, 1],
                old_short: "Soren".into(),
                opposes: true,
            }],
            full: Default::default(),
            facts: vec!["The capital of Rula is Taren.".into()],
            held: vec![held_q],
            probes: Vec::new(),
            checks: Vec::new(),
            pool: Vec::new(),
            thinks: false,
            document: false,
            stale: Default::default(),
        };
        let got = expected(&plan);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].old, "");
        assert_eq!(got[1].question, training.question);
        assert_eq!(got[1].old_short, "Soren");
        assert_eq!(got[1].old_ids, [8, 4, 1]);
        assert!(got[1].reject_old);
    }
}
