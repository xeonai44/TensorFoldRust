//! One fact's writer, fitting and acceptance gate, with opt-in capacity
//! retries after checked deletion.
//!
//! Port of `zig/src/server/slide_fact.zig` (81 lines). The lesson writer
//! is `slide_lesson::lesson`; corrections, metrics, recheck, capacity
//! and shrink flows ride their ported modules. The upstream `gone`
//! client-left check is the stream's `Out::check`.

use crate::errors::Refused;
use crate::slide::{self, Out};
use crate::slide_capacity;
use crate::slide_context;
use crate::slide_correction;
use crate::slide_lesson::{self, Teacher};
use crate::slide_metrics_route;
use crate::slide_recall_input::Item;
use crate::slide_replace;
use crate::slide_reserved::Reserved;
use crate::slide_teacher;
use crate::slide_words;
use crate::state::AppState;
use serde_json::json;

/// A fact the lesson could not learn, and why (upstream `slide.zig:155
/// missed` with the metrics receipt).
fn missed(state: &AppState, out: &Out, id: u32, why: &str) {
    slide_metrics_route::unmeasured(state, id, why);
    state.slide.note(id, why);
    state.slide.mark(id, crate::slide_graph::State::Missed);
    out.event(
        "learned",
        json!({ "id": id, "recalled": false, "message": why }),
    );
}

/// Earlier chat facts `fact` replaces, their neurons retired and marked
/// replaced (upstream `slide.zig:390 giveWay`).
fn give_way(state: &AppState, fact: &str, id: u32) -> Vec<crate::slide_graph::Fact> {
    let olds = match slide_replace::replaced(state, fact, id) {
        Ok(o) => o,
        Err(_) => return Vec::new(),
    };
    if olds.is_empty() {
        return Vec::new();
    }
    let mut neurons: Vec<tensorfold_engine::learn::Neuron> = Vec::new();
    for o in &olds {
        neurons.extend_from_slice(&o.neurons);
    }
    match slide::run(
        state,
        &slide_lesson::OwnedRequest {
            retire: neurons,
            ..Default::default()
        },
    ) {
        slide::Outcome::Failed(_) | slide::Outcome::Refused(_) => return Vec::new(),
        _ => {}
    }
    for o in &olds {
        state.slide.note(o.id, &format!("replaced by fact {id}"));
        state
            .slide
            .mark(o.id, crate::slide_graph::State::Replaced);
    }
    olds
}

/// The facts `id` replaced, put back as they were (upstream `slide.zig:407
/// putBack`).
fn put_back(state: &AppState, olds: &[crate::slide_graph::Fact], id: u32) {
    if olds.is_empty() {
        return;
    }
    match slide::run(
        state,
        &slide_lesson::OwnedRequest {
            unretire: true,
            ..Default::default()
        },
    ) {
        slide::Outcome::Failed(_) | slide::Outcome::Refused(_) => return,
        _ => {}
    }
    for o in olds {
        crate::log::line(&format!(
            "slide: fact {id} was not learned, so \"{}\" (fact {}) is put back",
            o.text, o.id
        ));
        state.slide.note(
            o.id,
            &format!("put back: fact {id}, which replaced it, was not learned"),
        );
        state
            .slide
            .mark(o.id, crate::slide_graph::State::Learned);
    }
}

fn try_capacity(
    state: &AppState,
    teacher: &mut Teacher,
    out: &Out,
    id: u32,
    why: &mut Option<String>,
) -> bool {
    match slide_capacity::make_room(state, teacher, out, id, why.as_deref()) {
        Ok(v) => v,
        Err(e) => {
            *why = Some(match e {
                slide_capacity::CapacityError::UsageAuditUnavailable => {
                    "automatic forgetting requires measured pocket usage for this engine".to_string()
                }
                slide_capacity::CapacityError::Failed(_) => "UsageAuditUnavailable".to_string(),
            });
            false
        }
    }
}

/// One fact's writer, fitting and acceptance gate (upstream
/// `slide_fact.zig:11 learn`). Returns whether the fact came back.
#[allow(clippy::too_many_arguments)]
pub fn learn(
    state: &AppState,
    teacher: &mut Teacher,
    out: &Out,
    fact: &str,
    id: u32,
    source: &str,
    facts: &[String],
    supplied: &[String],
    recall: &[Item],
    reserved: Reserved,
    correcting: bool,
) -> bool {
    state.slide.mark(id, crate::slide_graph::State::Learning);
    state.slide.phase(id, crate::slide_graph::Phase::Writing);
    out.event("learning", json!({ "id": id }));
    out.stage(id, "writing");
    if let Err(why) = slide_metrics_route::prepare(state, id, fact, recall) {
        missed(state, out, id, why);
        return false;
    }
    let mut retired = false;
    loop {
        let mut kept = [false];
        let written = crate::slide_graph::now_ms();
        // a chat fact not about the user ("The Quillon bridge is
        // 1,312 metres long.") learns as a document's does
        let document = source != "chat" || !slide_words::first_person(fact);
        let mut gave = if document || correcting {
            Vec::new()
        } else {
            give_way(state, fact, id)
        };
        let told = [fact.to_string()];
        let mut plan = match slide_lesson::with_recall(
            state,
            teacher,
            &told,
            &mut kept,
            document,
            facts,
            supplied,
            reserved.clone(),
        ) {
            Ok(Some(p)) => p,
            Ok(None) => {
                missed(state, out, id, "too few clean answers to learn from");
                put_back(state, &gave, id);
                return false;
            }
            Err(e) => {
                missed(state, out, id, &e.message);
                put_back(state, &gave, id);
                return false;
            }
        };
        if correcting {
            if let Err(e) = slide_correction::prepare(state, &mut plan, false) {
                missed(state, out, id, &e.to_string());
                put_back(state, &gave, id);
                return false;
            }
        }
        plan.full.reuse_deleted = retired;
        crate::log::line(&format!(
            "slide: fact {id}'s lesson written in {:.1} s",
            (crate::slide_graph::now_ms() - written) as f64 / 1000.0
        ));
        if let Err(e) = slide_correction::record(state, id, &plan) {
            missed(state, out, id, &e.to_string());
            put_back(state, &gave, id);
            return false;
        }
        let mut result = slide::rounds_flow(state, teacher, &plan, out, id);
        if !retired
            && state.config.slide_forget
            && result.why.as_deref() == Some("PocketFull")
        {
            teacher.ended(false);
            put_back(state, &gave, id);
            gave = Vec::new();
            if try_capacity(state, teacher, out, id, &mut result.why) {
                retired = true;
                state.slide.phase(id, crate::slide_graph::Phase::Writing);
                out.stage(id, "writing");
                continue;
            }
        }
        let back = result.recalled.len() == 1 && result.recalled[0];
        teacher.ended(back); // a lesson given up leaves the next one's checks as if it never ran
        if !back {
            put_back(state, &gave, id);
        }
        if back && slide_teacher::refresh(state, teacher, &plan.stale).is_err() {
            teacher.forget_answers();
        }
        slide_metrics_route::unmeasured(
            state,
            id,
            result
                .why
                .as_deref()
                .unwrap_or("the lesson did not reach the commit checks"),
        );
        if let Some(why) = &result.why {
            state.slide.note(id, why);
        }
        state.slide.mark(
            id,
            if back {
                crate::slide_graph::State::Learned
            } else {
                crate::slide_graph::State::Missed
            },
        );
        if back {
            slide_context::chain_after(state, id, &plan);
        }
        if back && document {
            for h in &plan.held {
                if !h.subject.is_empty() && h.context.is_empty() {
                    teacher.remember(&h.subject, &h.question, &h.answer);
                }
            }
        }
        if let Some(why) = &result.why {
            out.event(
                "learned",
                json!({ "id": id, "recalled": back, "steps": result.steps, "message": why }),
            );
        } else {
            out.event(
                "learned",
                json!({ "id": id, "recalled": back, "steps": result.steps }),
            );
        }
        return back;
    }
}

/// `refused` keeps the error type referenced for callers linking against it.
pub fn refused(e: Refused) -> String {
    e.message
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: with no engine and no model, no facts are learned and
    /// the missed helper records the reason on the graph.
    #[test]
    fn missed_marks_the_fact_missed_and_notes_the_reason() {
        let state = AppState::new(crate::Config::new("m".into()));
        let id = state.slide.add("I like blue.", "chat", 1);
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let out = Out::new(tx);
        missed(&state, &out, id, "too few clean answers to learn from");
        let f = state.slide.find(id).unwrap();
        assert_eq!(f.state, crate::slide_graph::State::Missed);
        assert_eq!(f.message, "too few clean answers to learn from");
        assert_eq!(refused(Refused::request("x")), "x");
    }

    /// Port-added: capacity retries without measured pocket usage turn
    /// into the explicit refusal wording.
    #[test]
    fn capacity_without_usage_audit_names_the_refusal() {
        let mut cfg = crate::Config::new("m".into());
        cfg.slide_forget = true;
        let state = AppState::new(cfg);
        let mut teacher = Teacher::default();
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let out = Out::new(tx);
        let id = state.slide.add("I like blue.", "chat", 1);
        let mut why = Some("PocketFull".to_string());
        assert!(!try_capacity(&state, &mut teacher, &out, id, &mut why));
        assert_eq!(
            why.as_deref(),
            Some("automatic forgetting requires measured pocket usage for this engine")
        );
    }
}
