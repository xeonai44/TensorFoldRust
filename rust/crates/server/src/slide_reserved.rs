//! Supplied recall prompts stay outside every lesson role under the drift
//! gate.
//!
//! Port of `zig/src/server/slide_reserved.zig` (76 lines).

use crate::errors::Refused;
use crate::slide_lesson::OwnedRequest;
use crate::state::AppState;
use tensorfold_engine::learn::LearnRequest;

pub const REFUSAL: &str = "the plan could not avoid the supplied recall wordings";

/// Whether `head` occurs in `ids` (upstream `slide_reserved.zig:11
/// contains`).
pub fn contains(ids: &[u32], head: &[u32]) -> bool {
    if head.is_empty() {
        return true;
    }
    ids.windows(head.len()).any(|w| w == head)
}

/// The gate compares the rendered token sequence, including the
/// tokenizer's own normalization (upstream `slide_reserved.zig:15
/// contaminated`).
pub fn contaminated(full: &LearnRequest<'_>, head: &[u32]) -> bool {
    for ex in full
        .train
        .iter()
        .chain(full.think.iter())
        .chain(full.held.iter())
        .chain(full.near.iter())
        .chain(full.keep.iter())
        .chain(full.asked.iter())
        .chain(full.unasked.iter())
        .chain(full.kept.iter())
    {
        if contains(ex.ids, head) {
            return true;
        }
    }
    false
}

/// The same scan over the port's owned request (an `api.LearnRequest` in
/// the owned shape the slide route builds).
pub fn contaminated_owned(full: &OwnedRequest, head: &[u32]) -> bool {
    for ex in full
        .train
        .iter()
        .chain(full.think.iter())
        .chain(full.held.iter())
        .chain(full.near.iter())
        .chain(full.keep.iter())
        .chain(full.asked.iter())
        .chain(full.unasked.iter())
        .chain(full.kept.iter())
    {
        if contains(&ex.ids, head) {
            return true;
        }
    }
    false
}

/// Upstream `slide_reserved.zig:22 Reserved`.
#[derive(Clone, Debug, Default)]
pub struct Reserved {
    pub heads: Vec<Vec<u32>>,
}

impl Reserved {
    /// The gate's prompt heads for the request's supplied recall items
    /// (upstream `slide_reserved.zig:25 init`).
    pub fn init(
        state: &AppState,
        recall: &[crate::slide_recall_input::Item],
    ) -> Result<Reserved, Refused> {
        let gate = state.config.slide_drift_gate;
        if !gate || recall.is_empty() {
            return Ok(Reserved::default());
        }
        let mut heads = Vec::with_capacity(recall.len());
        for r in recall {
            let ex = crate::slide_ask::prompt_only(state, None, &r.question)?;
            heads.push(ex.ids);
        }
        Ok(Reserved { heads })
    }

    /// Whether any reserved head occurs in `ids` (upstream
    /// `slide_reserved.zig:32 reads`).
    pub fn reads(&self, ids: &[u32]) -> bool {
        self.heads.iter().any(|head| contains(ids, head))
    }

    /// Whether `q` renders with a reserved head (upstream
    /// `slide_reserved.zig:37 question`).
    pub fn question(&self, state: &AppState, q: &str) -> Result<bool, Refused> {
        if self.heads.is_empty() {
            return Ok(false);
        }
        let ex = crate::slide_ask::prompt_only(state, None, q)?;
        Ok(self.reads(&ex.ids))
    }

    /// Also cover router, keep and contextual examples, using the gate's
    /// complete-role scan (upstream `slide_reserved.zig:43 clean`).
    pub fn clean(&self, full: &OwnedRequest) -> OwnedRequest {
        if self.heads.is_empty() {
            return full.clone();
        }
        let keep = |xs: &[crate::slide_lesson::Example]| -> Vec<crate::slide_lesson::Example> {
            xs.iter()
                .filter(|ex| !self.reads(&ex.ids))
                .cloned()
                .collect()
        };
        OwnedRequest {
            train: keep(&full.train),
            think: keep(&full.think),
            against: keep(&full.against),
            held: keep(&full.held),
            near: keep(&full.near),
            keep: keep(&full.keep),
            asked: keep(&full.asked),
            unasked: keep(&full.unasked),
            kept: keep(&full.kept),
            ..full.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slide_lesson::Example;

    /// Mirrors `slide_reserved.zig` "Slide metrics: reserved cleaning covers
    /// exactly the gate's example roles".
    #[test]
    fn reserved_cleaning_covers_exactly_the_gates_example_roles() {
        let head = [1u32, 2, 3];
        let reserved = Reserved {
            heads: vec![head.to_vec()],
        };
        let clean = Example {
            ids: vec![1, 3, 2],
            start: 1,
            ..Example::default()
        };
        let dirty = Example {
            ids: vec![9, 1, 2, 3, 8],
            start: 1,
            ..Example::default()
        };
        fn role_mut(r: &mut OwnedRequest, idx: usize) -> &mut Vec<Example> {
            match idx {
                0 => &mut r.train,
                1 => &mut r.think,
                2 => &mut r.held,
                3 => &mut r.near,
                4 => &mut r.keep,
                5 => &mut r.asked,
                6 => &mut r.unasked,
                _ => &mut r.kept,
            }
        }
        for idx in 0..8 {
            let mut full = OwnedRequest::default();
            role_mut(&mut full, idx).extend([clean.clone(), dirty.clone()]);
            assert!(contaminated_owned(&full, &head));
            let mut filtered = reserved.clean(&full);
            assert!(!contaminated_owned(&filtered, &head));
            let role = role_mut(&mut filtered, idx);
            assert_eq!(role.len(), 1);
            assert_eq!(role[0].ids, clean.ids);
            let unchanged = Reserved::default().clean(&full);
            assert_eq!(role_mut(&mut { unchanged }, idx).len(), 2);
        }
    }
}
