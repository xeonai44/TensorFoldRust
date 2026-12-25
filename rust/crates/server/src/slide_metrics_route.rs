//! Gate-only request parsing and receipts around the existing lesson
//! route.
//!
//! Port of `zig/src/server/slide_metrics_route.zig` (32 lines).

use crate::slide_recall_input::{self, Item};
use crate::state::AppState;
use serde_json::Value;

/// The request's supplied recall items, when the drift gate is on
/// (upstream `slide_metrics_route.zig:10 read`; a refusal's message).
pub fn read(state: &AppState, body: &Value) -> Result<Vec<Item>, &'static str> {
    if !state.config.slide_drift_gate {
        return Ok(Vec::new());
    }
    slide_recall_input::read(body).map_err(|_| slide_recall_input::MESSAGE)
}

/// Save the supplied recall set for `fact` and refuse when none matches
/// (upstream `slide_metrics_route.zig:18 prepare`). Returns the miss
/// message on refusal.
pub fn prepare(
    state: &AppState,
    id: u32,
    fact: &str,
    recall: &[Item],
) -> Result<(), &'static str> {
    if !state.config.slide_drift_gate {
        return Ok(());
    }
    let external = slide_recall_input::select(recall, fact);
    if crate::slide_metrics_store::supplied(&state.slide, id, &external).is_err() {
        return Err("the supplied recall set could not be saved");
    }
    if external.is_empty() {
        return Err(
            "--slide-drift-gate requires supplied recall wordings for this exact fact",
        );
    }
    Ok(())
}

/// Record an unmeasured candidate under the gate (upstream
/// `slide_metrics_route.zig:30 unmeasured`).
pub fn unmeasured(state: &AppState, id: u32, why: &str) {
    if state.config.slide_drift_gate {
        let _ = crate::slide_metrics_store::unmeasured(&state.slide, id, why);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: a body without recall reads as an empty set; recall
    /// selection keeps only the fact's entries and refuses a missing one.
    #[test]
    fn recall_selection_is_per_fact_and_missing_is_refused() {
        let items = slide_recall_input::read(&serde_json::json!({
            "recall": [
                {"fact": "I like blue.", "question": "Colour?", "answer": "blue"},
                {"fact": "I like red.", "question": "Colour?", "answer": "red"}
            ]
        }))
        .unwrap();
        let picked = slide_recall_input::select(&items, "I like blue.");
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].short, "blue");
        assert!(slide_recall_input::select(&items, "I like green.").is_empty());
    }
}
