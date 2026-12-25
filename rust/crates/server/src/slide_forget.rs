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

// ---------------------------------------------------------------------------
// Route transaction and engine-driven delete (upstream slide_forget.zig:34
// route / :75 admit / :108 delete / :114 deleteMany). macOS-gated with the
// rest of the live slide surface (`AppState.teacher` lives there).
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
pub use transaction::*;

#[cfg(target_os = "macos")]
mod transaction {
    use super::{describe, find, nothing, outcome, Refused, BUSY};
    use crate::errors::Refused as ServerRefused;
    use crate::slide::{self, Out, Outcome};
    use crate::slide_forget_many::{self, Batch};
    use crate::slide_graph::{self, Fact, State};
    use crate::slide_graph_delete;
    use crate::slide_lesson::{OwnedRequest, Teacher};
    use crate::slide_recheck::{self, Ask, Miss};
    use crate::slide_teacher;
    use crate::state::AppState;
    use axum::body::Bytes;
    use axum::extract::{Path, State as AxumState};
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Response};
    use serde_json::{json, Value};
    use std::sync::{Arc, MutexGuard};
    use tensorfold_engine::learn::{LearnError, Neuron};

    const BODY_LIMIT: usize = 32 * 1024 * 1024;

    /// A write failure with the OS cause recorded, when there is one
    /// (upstream `writeName`). The port's graph errors carry the cause in
    /// their own name (`GraphWrite`/`GraphRename`).
    fn write_name(e: &slide_graph::Error) -> String {
        e.name().to_string()
    }

    /// Why a delete cannot run now, else the learning lock held (upstream
    /// `slide_forget.zig:75 admit`).
    pub fn admit(
        state: &AppState,
    ) -> Result<MutexGuard<'_, Teacher>, Refused> {
        let guard = state.teacher.try_lock().map_err(|_| Refused {
            code: 503,
            message: BUSY.to_string(),
        })?;
        match slide::run(state, &OwnedRequest::default()) {
            Outcome::Refused(LearnError::Unsupported) => Err(Refused {
                code: 501,
                message: "this engine does not learn: serve its model with --slide".to_string(),
            }),
            Outcome::Refused(LearnError::Busy | LearnError::Closed) => Err(Refused {
                code: 503,
                message: "the engine cannot take a delete request now".to_string(),
            }),
            Outcome::Failed(message) => Err(Refused {
                code: 503,
                message: slide::engine_words(&message),
            }),
            _ => Ok(guard),
        }
    }

    /// The admission check without holding the lock across a response:
    /// returns the refusal, if any (the route reacquires before running).
    pub fn admit_refusal(state: &AppState) -> Option<Refused> {
        match admit(state) {
            Ok(guard) => {
                drop(guard);
                None
            }
            Err(r) => Some(r),
        }
    }

    /// DELETE /v1/slide/fact/{id} (upstream `slide_forget.zig:34 route`).
    pub async fn route(
        AxumState(state): AxumState<Arc<AppState>>,
        Path(raw_id): Path<String>,
        body: Bytes,
    ) -> Response {
        if body.len() > BODY_LIMIT {
            return slide::refuse(400, "request body exceeds the 32 MiB limit");
        }
        let raw = if body.is_empty() { "{}" } else { &String::from_utf8_lossy(&body) };
        let parsed: Value = match serde_json::from_str(raw) {
            Ok(v) => v,
            Err(e) => return slide::refuse(400, &e.to_string()),
        };
        let reason = parsed
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("deleted on request")
            .to_string();
        let Ok(id) = raw_id.parse::<u32>() else {
            return slide::refuse(
                400,
                "a fact's id is a whole number, as GET /v1/slide/graph lists it",
            );
        };
        let folded = state
            .engine_info
            .as_ref()
            .is_some_and(|i| i.folded_memory);
        if folded {
            return crate::slide::sse_response(state, move |state, out| {
                crate::slide_memory::forget_one(&state, out, id, &reason);
                out.done();
            });
        }
        if let Some(r) = admit_refusal(&state) {
            return slide::refuse(r.code, &r.message);
        }
        let Some(found) = state.slide.find(id) else {
            return slide::refuse(404, &format!("no fact {id} in the graph"));
        };
        if nothing(&found).is_none() {
            if let Err((code, why)) = crate::slide::keep_originals(&state) {
                return slide::refuse(code, &why);
            }
        }
        slide::sse_response(state, move |state, out| {
            let guard = match admit(&state) {
                Ok(g) => g,
                Err(r) => {
                    out.fail(&r.message);
                    return;
                }
            };
            let facts = slide_graph_delete::snapshot(&state.slide);
            let at = match find(&facts, id) {
                Some(at) => at,
                None => {
                    out.fail(&format!("no fact {id} in the graph"));
                    return;
                }
            };
            out.event(
                "fact",
                json!({
                    "id": id,
                    "text": facts[at].text,
                    "state": facts[at].state.as_str(),
                }),
            );
            if let Some(why) = nothing(&facts[at]) {
                out.event(
                    "forgot",
                    json!({
                        "id": id,
                        "deleted": false,
                        "state": facts[at].state.as_str(),
                        "message": why,
                    }),
                );
                out.done();
                return;
            }
            let mut teacher = guard;
            if let Err(e) = delete(&state, &mut teacher, out, &facts, at, &reason) {
                out.fail(&e);
                return;
            }
            out.done();
        })
    }

    /// Fact `at` zeroed, every learned fact it leaves asked again, then
    /// written or put back whole (upstream `slide_forget.zig:108 delete`).
    pub fn delete(
        state: &AppState,
        teacher: &mut Teacher,
        out: &Out,
        facts: &[Fact],
        at: usize,
        reason: &str,
    ) -> Result<(), String> {
        delete_many(state, teacher, out, facts, &[at], reason)
    }

    struct After {
        said: Vec<String>,
        got: Vec<bool>,
        miss: Option<Miss>,
    }

    /// Every selected fact cut together, checked together and written
    /// together, or put back together (upstream `deleteMany`).
    pub fn delete_many(
        state: &AppState,
        teacher: &mut Teacher,
        out: &Out,
        facts: &[Fact],
        ats: &[usize],
        reason: &str,
    ) -> Result<(), String> {
        let began = slide_graph::now_ms();
        let batch = slide_forget_many::plan(facts, ats).map_err(|e| e.name().to_string())?;
        let id = batch.ids[0];
        let selected = batch.ids.len();
        let kept = &batch.facts;
        let left = kept.len().saturating_sub(selected);
        let thinks = slide_teacher::thinks(state, teacher).map_err(|e| e.message.clone())?;
        let asks = slide_recheck::plan(kept, thinks);
        out.event(
            "checking",
            json!({
                "id": id,
                "selected": selected,
                "when": "before",
                "facts": left,
                "questions": asks.len(),
            }),
        );
        let said = slide_recheck::ask(state, &asks, false).map_err(|e| e.message.clone())?;
        let was = slide_recheck::brings(kept, &asks, &said, None);
        let zeroed: u32 = match slide::run(
            state,
            &OwnedRequest {
                forget: batch.neurons.clone(),
                ..OwnedRequest::default()
            },
        ) {
            Outcome::Learned { steps, .. } => steps,
            Outcome::Failed(message) => {
                let _ = put_back(state);
                ended_many(out, &batch, None, &slide::engine_words(&message));
                return Ok(());
            }
            Outcome::Refused(_) => {
                ended_many(out, &batch, None, "the engine could not take the delete");
                return Ok(());
            }
            Outcome::None => {
                ended_many(
                    out,
                    &batch,
                    None,
                    "this learner keeps its lessons outside a pocket of neurons, so it cannot delete one",
                );
                return Ok(());
            }
        };
        if zeroed == 0 {
            match crate::slide_correction::after_cut(state, kept, selected) {
                Ok(Some(m)) => {
                    ended_many(out, &batch, None, &m.why);
                    return Ok(());
                }
                Err(e) => {
                    ended_many(out, &batch, None, &e.to_string());
                    return Ok(());
                }
                Ok(None) => {}
            }
            if batch.states.iter().any(|s| *s != State::Deleting) {
                ended_many(
                    out,
                    &batch,
                    None,
                    "nothing to delete: the selected neurons hold nothing in the pocket",
                );
                return Ok(());
            }
            teacher.forget_fact(&batch.questions);
            if let Err(e) = slide_graph_delete::remove_many(
                &state.slide,
                &batch.ids,
                slide_graph::now_ms(),
                reason,
            ) {
                ended_many(
                    out,
                    &batch,
                    Some(State::Deleting),
                    &format!(
                        "the neurons are silent, but the graph file could not be written ({}); send the same delete again",
                        write_name(&e)
                    ),
                );
                return Ok(());
            }
            completed(out, &batch, 0, "deleted: an earlier delete had reached the shards (its neurons were silent already), and the graph file now records it");
            return Ok(());
        }
        out.event(
            "zeroed",
            json!({
                "id": id,
                "selected": selected,
                "neurons": zeroed,
            }),
        );
        crate::log::line(&format!(
            "slide: {selected} selected facts' {zeroed} neurons silenced; {} questions of {} facts asked again",
            asks.len(),
            kept.len()
        ));
        out.event(
            "checking",
            json!({
                "id": id,
                "selected": selected,
                "when": "after",
                "facts": left,
                "questions": asks.len(),
            }),
        );
        let after = match check(state, kept, &asks, &said, &was, selected) {
            Ok(a) => a,
            Err(e) => {
                let back = put_back(state);
                ended_many(
                    out,
                    &batch,
                    None,
                    &format!(
                        "the checks after the cut failed ({e}), nothing was written, and {}",
                        if back {
                            "the delete was put back"
                        } else {
                            slide::UNPLACED
                        }
                    ),
                );
                return Ok(());
            }
        };
        for (i, f) in kept.iter().enumerate() {
            out.event(
                "checked",
                json!({
                    "id": f.id,
                    "deleted": i < selected,
                    "before": slide_recheck::recalled(&asks, &was, i),
                    "after": slide_recheck::recalled(&asks, &after.got, i),
                }),
            );
        }
        if let Some(m) = &after.miss {
            let why = describe(kept, &asks, &after.said, m);
            let back = put_back(state);
            let note = format!("a delete was put back: {why}");
            for fid in &batch.ids {
                state.slide.note(*fid, &note);
            }
            ended_many(
                out,
                &batch,
                None,
                &format!(
                    "nothing was written, and {}: {why}",
                    if back {
                        "the delete was put back as it was"
                    } else {
                        slide::UNPLACED
                    }
                ),
            );
            return Ok(());
        }
        let summary = if selected == 1 {
            outcome(facts, id, zeroed, left)
        } else {
            format!(
                "deleted {selected} selected facts: {zeroed} neurons silenced and written; {left} retained facts rechecked"
            )
        };
        if let Err(e) = slide_graph_delete::record_many(&state.slide, &batch.ids, State::Deleting) {
            let why = write_name(&e); // before the put-back, whose own writes would replace the cause
            let back = put_back(state);
            ended_many(
                out,
                &batch,
                None,
                &format!(
                    "the graph file could not be written ({why}), nothing was written, and {}",
                    if back {
                        "the delete was put back"
                    } else {
                        slide::UNPLACED
                    }
                ),
            );
            return Ok(());
        }
        if let Some(failed) = slide::save_all(state) {
            unsaved(state, out, &batch, &failed);
            return Ok(());
        }
        teacher.forget_fact(&batch.questions);
        if let Err(e) = slide_graph_delete::remove_many(
            &state.slide,
            &batch.ids,
            slide_graph::now_ms(),
            reason,
        ) {
            ended_many(
                out,
                &batch,
                Some(State::Deleting),
                &format!(
                    "the shards are written without the selected facts, but the graph file could not be ({}): it still marks them deleting; send the same delete again to settle it",
                    write_name(&e)
                ),
            );
            return Ok(());
        }
        crate::log::line(&format!(
            "slide: {selected} selected facts deleted in {:.1} s: {zeroed} neurons silenced and written, {left} retained facts checked",
            (slide_graph::now_ms() - began) as f64 / 1000.0
        ));
        completed(out, &batch, zeroed, &summary);
        Ok(())
    }

    fn ended_many(out: &Out, batch: &Batch, state: Option<State>, message: &str) {
        for (id, was) in batch.ids.iter().zip(batch.states.iter()) {
            ended(out, *id, state.unwrap_or(*was), message);
        }
    }

    fn completed(out: &Out, batch: &Batch, zeroed: u32, message: &str) {
        for id in &batch.ids {
            if batch.ids.len() == 1 {
                out.event(
                    "forgot",
                    json!({
                        "id": id,
                        "deleted": true,
                        "state": "deleted",
                        "neurons": zeroed,
                        "message": message,
                    }),
                );
            } else {
                out.event(
                    "forgot",
                    json!({
                        "id": id,
                        "selected": batch.ids.len(),
                        "deleted": true,
                        "state": "deleted",
                        "total_neurons": zeroed,
                        "message": message,
                    }),
                );
            }
        }
    }

    fn ended(out: &Out, id: u32, state: State, message: &str) {
        crate::log::line(&format!(
            "slide: fact {id} is not deleted (the graph file says {}): {message}",
            state.as_str()
        ));
        out.event(
            "forgot",
            json!({
                "id": id,
                "deleted": false,
                "state": state.as_str(),
                "message": message,
            }),
        );
    }

    fn unsaved(state: &AppState, out: &Out, batch: &Batch, failed: &str) {
        let back = put_back(state);
        let again = if back { slide::save_all(state) } else { Some(failed.to_string()) };
        if let Some(again) = again {
            ended_many(
                out,
                batch,
                Some(State::Deleting),
                &format!(
                    "the shards could not be written ({again}), and {}: the folder may hold part of the delete, and the graph file marks the selected facts deleting; send the same delete again once the folder can be written",
                    if back {
                        "writing them back as they were failed too"
                    } else {
                        slide::UNPLACED
                    }
                ),
            );
            return;
        }
        if let Err(e) = slide_graph_delete::record_states(&state.slide, &batch.ids, &batch.states) {
            ended_many(
                out,
                batch,
                Some(State::Deleting),
                &format!(
                    "the shards could not be written ({failed}), so the delete was put back and the folder written as it was, but the graph file could not be ({}); send the same delete again to settle it",
                    write_name(&e)
                ),
            );
            return;
        }
        ended_many(
            out,
            batch,
            None,
            &format!(
                "the shards could not be written ({failed}), so the delete was put back and the folder written as it was: the folder and the graph file are as they were"
            ),
        );
    }

    fn check(
        state: &AppState,
        kept: &[Fact],
        asks: &[Ask],
        before_said: &[String],
        was: &[bool],
        removed: usize,
    ) -> Result<After, String> {
        let said = slide_recheck::ask(state, asks, false).map_err(|e| e.message.clone())?;
        let got = slide_recheck::brings(kept, asks, &said, Some(before_said));
        let mut still: Vec<Ask> = Vec::new();
        let mut where_: Vec<usize> = Vec::new();
        for (i, (x, g)) in asks.iter().zip(got.iter()).enumerate() {
            if x.fact < removed && *g {
                still.push(x.clone());
                where_.push(i);
            }
        }
        let mut shipped = vec![false; asks.len()];
        if !still.is_empty() {
            let base_said = slide_recheck::ask(state, &still, true).map_err(|e| e.message.clone())?;
            let base = slide_recheck::brings(kept, &still, &base_said, None);
            for (i, b) in where_.into_iter().zip(base) {
                shipped[i] = b;
            }
        }
        let mut miss = slide_recheck::judge_many(asks, was, &got, &shipped, kept.len(), removed);
        if miss.is_none() {
            match crate::slide_correction::after_cut(state, kept, removed) {
                Ok(m) => miss = m,
                Err(e) => return Err(e.to_string()),
            }
        }
        if miss.is_none() && state.config.slide_forget_fail != 0 {
            for (offset, f) in kept[removed.min(kept.len())..].iter().enumerate() {
                if f.id == state.config.slide_forget_fail {
                    miss = Some(Miss {
                        fact: removed + offset,
                        ask: None,
                        why: "a test build's TF_SLIDE_FORGET_FAIL fails its check".to_string(),
                    });
                    break;
                }
            }
        }
        Ok(After { said, got, miss })
    }

    fn put_back(state: &AppState) -> bool {
        matches!(
            slide::run(
                state,
                &OwnedRequest {
                    unforget: true,
                    ..OwnedRequest::default()
                }
            ),
            Outcome::Learned { .. }
        )
    }

    // The route's refusal is mapped through the shared slide refusal body.
    #[allow(dead_code)]
    fn refusal(code: u16, message: &str) -> Response {
        (
            StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST),
            axum::Json(json!({ "error": { "message": message, "type": "invalid_request_error" } })),
        )
            .into_response()
    }

    #[allow(dead_code)]
    fn unused(_: ServerRefused, _: &[Neuron]) {}
}
