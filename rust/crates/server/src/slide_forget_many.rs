//! Explicit fact IDs selected for one delete; graph links never add
//! another fact to the transaction.
//!
//! Port of `zig/src/server/slide_forget_many.zig` (102 lines).

use crate::slide_forget;
use crate::slide_graph::{Fact, State};
use serde_json::Value;
use tensorfold_engine::learn::Neuron;

/// Upstream `slide_forget_many.zig:15 Batch`.
#[derive(Clone, Debug, Default)]
pub struct Batch {
    pub ids: Vec<u32>,
    pub states: Vec<State>,
    /// selected facts in request order, then every remaining learned fact
    /// with neurons (what is checked after the cut)
    pub facts: Vec<Fact>,
    pub neurons: Vec<Neuron>,
    pub questions: Vec<String>,
}

/// The selection failures (upstream error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingIds,
    BadIds,
    NoSuchFact,
    DuplicateFact,
    FactNotLearned,
    FactPinned,
}

impl Error {
    pub fn name(self) -> &'static str {
        match self {
            Error::MissingIds => "MissingIds",
            Error::BadIds => "BadIds",
            Error::NoSuchFact => "NoSuchFact",
            Error::DuplicateFact => "DuplicateFact",
            Error::FactNotLearned => "FactNotLearned",
            Error::FactPinned => "FactPinned",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The selected indices into `facts` (upstream `slide_forget_many.zig:23
/// indices`).
pub fn indices(body: &Value, facts: &[Fact]) -> Result<Vec<usize>, Error> {
    let Some(raw) = body.get("ids") else {
        return Err(Error::MissingIds);
    };
    let Some(raw) = raw.as_array() else {
        return Err(Error::BadIds);
    };
    if raw.is_empty() || raw.len() > 256 {
        return Err(Error::BadIds);
    }
    let mut ats: Vec<usize> = Vec::with_capacity(raw.len());
    for v in raw {
        let Some(id) = v.as_i64() else {
            return Err(Error::BadIds);
        };
        if id <= 0 || id > i64::from(u32::MAX) {
            return Err(Error::BadIds);
        }
        let at = facts
            .iter()
            .position(|f| f.id == id as u32)
            .ok_or(Error::NoSuchFact)?;
        if ats.contains(&at) {
            return Err(Error::DuplicateFact);
        }
        if slide_forget::nothing(&facts[at]).is_some() {
            return Err(Error::FactNotLearned);
        }
        ats.push(at);
    }
    Ok(ats)
}

/// The transaction's selected ids/states and what it checks (upstream
/// `slide_forget_many.zig:39 plan`).
pub fn plan(facts: &[Fact], ats: &[usize]) -> Result<Batch, Error> {
    if ats.is_empty() || ats.len() > 256 {
        return Err(Error::BadIds);
    }
    let mut ids = Vec::with_capacity(ats.len());
    let mut states = Vec::with_capacity(ats.len());
    let mut order: Vec<Fact> = Vec::new();
    let mut neurons: Vec<Neuron> = Vec::new();
    let mut questions: Vec<String> = Vec::new();
    for (i, at) in ats.iter().enumerate() {
        if *at >= facts.len() {
            return Err(Error::NoSuchFact);
        }
        if ats[..i].contains(at) {
            return Err(Error::DuplicateFact);
        }
        let f = &facts[*at];
        if f.pinned {
            return Err(Error::FactPinned);
        }
        ids.push(f.id);
        states.push(f.state);
        order.push(f.clone());
        for x in &f.neurons {
            if !neurons
                .iter()
                .any(|y| x.layer == y.layer && x.neuron == y.neuron)
            {
                neurons.push(*x);
            }
        }
        for x in &f.answers {
            questions.push(x.question.clone());
        }
        questions.extend(f.questions.iter().cloned());
    }
    for (i, f) in facts.iter().enumerate() {
        if !ats.contains(&i) && f.state == State::Learned && !f.neurons.is_empty() {
            order.push(f.clone());
        }
    }
    Ok(Batch {
        ids,
        states,
        facts: order,
        neurons,
        questions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::learn::{Neuron, NeuronKey};

    fn fixture() -> Vec<Fact> {
        let ns = |layer: u16| {
            vec![Neuron {
                layer,
                neuron: 0,
                key: NeuronKey::Reply,
            }]
        };
        vec![
            Fact {
                id: 1,
                text: "The head of sales at Vale is Mira.".into(),
                source: "chat".into(),
                at: 1,
                state: State::Learned,
                neurons: ns(0),
                questions: vec!["Who heads sales at Vale?".into()],
                ..Fact::default()
            },
            Fact {
                id: 2,
                text: "Mira is the head of sales at Vale.".into(),
                source: "chat".into(),
                at: 1,
                state: State::Learned,
                neurons: ns(1),
                questions: vec!["Who heads sales at Vale?".into()],
                ..Fact::default()
            },
            Fact {
                id: 3,
                text: "I like blue.".into(),
                source: "chat".into(),
                at: 1,
                state: State::Learned,
                neurons: ns(2),
                questions: vec!["What colour do I like?".into()],
                ..Fact::default()
            },
        ]
    }

    /// Mirrors `slide_forget_many_test.zig` "IDs are explicit distinct
    /// positive integers and the entire request is validated".
    #[test]
    fn ids_are_explicit_distinct_positive_integers_and_the_entire_request_is_validated() {
        let facts = fixture();
        for body in [
            serde_json::json!({}),
            serde_json::json!({"ids": []}),
            serde_json::json!({"ids": [1, 1]}),
            serde_json::json!({"ids": [0]}),
            serde_json::json!({"ids": [1, 999]}),
            serde_json::json!({"ids": [1, 2.0]}),
            serde_json::json!({"ids": [true]}),
            serde_json::json!({"ids": ["1"]}),
        ] {
            assert!(indices(&body, &facts).is_err(), "accepted {body}");
        }
        let ats = indices(&serde_json::json!({"ids": [2, 1]}), &facts).unwrap();
        assert_eq!(ats, vec![1, 0]);
        let batch = plan(&facts, &ats).unwrap();
        assert_eq!(batch.ids, vec![2, 1]);
        assert_eq!(batch.facts.len(), 3);
        assert_eq!(batch.neurons.len(), 2);
    }

    /// Mirrors `slide_correction_test.zig` "refuses a dependent correction
    /// before a combined delete could strand it".
    #[test]
    fn a_missed_fact_cannot_enter_and_plan_lists_retained_learned_facts() {
        let mut facts = fixture();
        facts[1].state = State::Missed;
        facts[1].neurons.clear();
        assert_eq!(
            indices(&serde_json::json!({"ids": [1, 2]}), &facts),
            Err(Error::FactNotLearned)
        );
        let batch = plan(&facts, &[2]).unwrap();
        assert_eq!(batch.ids, vec![3]);
        assert_eq!(batch.neurons.len(), 1);
    }

    /// Mirrors `slide_forget_many_test.zig` "a pinned fact cannot enter even
    /// a direct delete transaction".
    #[test]
    fn a_pinned_fact_cannot_enter_even_a_direct_delete_transaction() {
        let mut facts = fixture();
        facts[2].pinned = true;
        assert_eq!(plan(&facts, &[2]).err(), Some(Error::FactPinned));
    }
}

// ---------------------------------------------------------------------------
// POST /v1/slide/facts route (upstream slide_forget_many.zig:67 route).
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
pub use route::route;

#[cfg(target_os = "macos")]
mod route {
    use super::{indices, Error};
    use crate::slide::{self, Out};
    use crate::slide_forget::{admit_refusal, delete_many};
    use crate::slide_graph::Fact;
    use crate::slide_graph_delete;
    use crate::state::AppState;
    use axum::body::Bytes;
    use axum::extract::State as AxumState;
    use axum::response::Response;
    use serde_json::{json, Value};
    use std::sync::Arc;

    const BODY_LIMIT: usize = 32 * 1024 * 1024;

    /// POST /v1/slide/facts (upstream `slide_forget_many.zig:67 route`).
    pub async fn route(
        AxumState(state): AxumState<Arc<AppState>>,
        body: Bytes,
    ) -> Response {
        if body.len() > BODY_LIMIT {
            return slide::refuse(400, "request body exceeds the 32 MiB limit");
        }
        let parsed: Value = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => return slide::refuse(400, &e.to_string()),
        };
        let folded = state
            .engine_info
            .as_ref()
            .is_some_and(|i| i.folded_memory);
        if folded {
            let reason = parsed
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("deleted on request")
                .to_string();
            let Some(raw_ids) = parsed.get("ids") else {
                return slide::refuse(400, "ids is required");
            };
            let Some(items) = raw_ids.as_array() else {
                return slide::refuse(400, "ids must be an array of fact ids");
            };
            if items.is_empty() || items.len() > 256 {
                return slide::refuse(400, "ids must contain 1 to 256 fact ids");
            }
            let mut ids = Vec::with_capacity(items.len());
            for v in items {
                let Some(iv) = v.as_i64() else {
                    return slide::refuse(400, "ids must be positive integers");
                };
                if iv <= 0 || iv > i64::from(u32::MAX) {
                    return slide::refuse(400, "ids must be positive integers");
                }
                ids.push(iv as u32);
            }
            return slide::sse_response(state, move |state, out| {
                crate::slide_memory::forget_many(&state, out, &ids, &reason);
                out.done();
            });
        }
        if let Some(r) = admit_refusal(&state) {
            return slide::refuse(r.code, &r.message);
        }
        let facts: Vec<Fact> = slide_graph_delete::snapshot(&state.slide);
        if let Err(e) = indices(&parsed, &facts) {
            let code = match e {
                Error::NoSuchFact => 404,
                Error::FactNotLearned => 409,
                _ => 400,
            };
            return slide::refuse(
                code,
                "ids must list 1 to 256 distinct learned fact IDs with neurons; every ID must exist and be deletable",
            );
        }
        let reason = parsed
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("deleted on request")
            .to_string();
        if let Err((code, why)) = crate::slide::keep_originals(&state) {
            return slide::refuse(code, &why);
        }
        slide::sse_response(state, move |state, out: &mut Out| {
            let guard = match crate::slide_forget::admit(&state) {
                Ok(g) => g,
                Err(r) => {
                    out.fail(&r.message);
                    return;
                }
            };
            let facts = slide_graph_delete::snapshot(&state.slide);
            let ats = match indices(&parsed, &facts) {
                Ok(a) => a,
                Err(e) => {
                    out.fail(e.name());
                    return;
                }
            };
            for at in &ats {
                out.event(
                    "fact",
                    json!({
                        "id": facts[*at].id,
                        "text": facts[*at].text,
                        "state": facts[*at].state.as_str(),
                    }),
                );
            }
            let mut teacher = guard;
            if let Err(e) = delete_many(&state, &mut teacher, out, &facts, &ats, &reason) {
                out.fail(&e);
                return;
            }
            out.done();
        })
    }
}
