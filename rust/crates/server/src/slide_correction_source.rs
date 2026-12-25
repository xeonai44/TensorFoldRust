//! Corrections target a shipped belief, never an answer supplied by
//! another pocket fact.
//!
//! Port of `zig/src/server/slide_correction_source.zig` (28 lines).

use crate::slide_correction::{self, CorrectionError};
use crate::slide_correction_ask as reads;
use crate::slide_lesson::Held;
use crate::state::AppState;

/// Refuse before training, naming the facts: their later deletion must not
/// invalidate an old-answer reference (upstream
/// `slide_correction_source.zig:10 independent`).
pub fn independent(
    state: &AppState,
    h: &Held,
    old: &str,
    ids: &[u32],
) -> Result<(), CorrectionError> {
    let base = reads::base(state, &h.question, &h.context)?;
    if base.finish_reason != "stop" {
        return Err(CorrectionError::CorrectionReferenceIncomplete);
    }
    let base_ids = reads::ids(&base)?;
    let changed = ids != base_ids.as_slice();
    let facts = crate::slide_graph_delete::snapshot(&state.slide);
    let mut names: Vec<String> = Vec::new();
    for f in &facts {
        if !matches!(f.state, crate::slide_graph::State::Learned) || f.neurons.is_empty() {
            continue;
        }
        // A matching kept value is conservatively refused even if several
        // pocket effects currently cancel.
        let mut matches = slide_correction::old_returned(&h.question, old, old, &f.text);
        for x in &f.answers {
            matches = matches || slide_correction::old_returned(&h.question, old, old, &x.answer);
        }
        if !changed && !matches {
            continue;
        }
        names.push(format!("fact {} (\"{}\")", f.id, f.text));
    }
    if !changed && names.is_empty() {
        return Ok(());
    }
    let who = if names.is_empty() {
        "pocket neurons missing from this graph".to_string()
    } else {
        names.join(", ")
    };
    Err(CorrectionError::Refused(format!(
        "correction refused: its old answer depends on, or matches, {who}; delete those facts before correcting it"
    )))
}
