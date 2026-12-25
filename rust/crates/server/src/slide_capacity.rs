//! Full-pocket policy: a least-used unpinned fact may leave only through
//! the normal checked delete transaction.
//!
//! Port of `zig/src/server/slide_capacity.zig` (24 lines).

use crate::slide::Out;
use crate::slide_forget;
use crate::slide_graph::{Fact, State};
use crate::slide_lesson::Teacher;
use crate::slide_usage;
use crate::state::AppState;

/// The capacity policy's failures (upstream `error.UsageAuditUnavailable`
/// plus the delete transaction's failure name).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapacityError {
    UsageAuditUnavailable,
    Failed(String),
}

impl CapacityError {
    pub fn name(&self) -> &str {
        match self {
            CapacityError::UsageAuditUnavailable => "UsageAuditUnavailable",
            CapacityError::Failed(m) => m,
        }
    }
}

impl std::fmt::Display for CapacityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for CapacityError {}

/// The least-used candidate and the reason its delete records
/// (upstream `makeRoom`'s choice and reason).
pub fn choose(facts: &[Fact], id: u32) -> Option<(usize, String)> {
    let chosen = slide_usage::least(facts, id)?;
    let at = facts.iter().position(|f| f.id == chosen)?;
    Some((
        at,
        format!(
            "least-used unpinned fact retired for fact {id} (uses {})",
            facts[at].uses
        ),
    ))
}

/// Called after rounds returned, so its failed lesson's exact drop has
/// finished before the cut starts (upstream `slide_capacity.zig:7
/// makeRoom`). Returns whether the chosen fact is now `deleted`.
///
/// The upstream `gone` client-left check is folded into `Out::check` in
/// `slide_forget` (the port's delete ignores it like `Stays` in the tests).
#[cfg(target_os = "macos")]
pub fn make_room(
    state: &AppState,
    teacher: &mut Teacher,
    out: &Out,
    id: u32,
    why: Option<&str>,
) -> Result<bool, CapacityError> {
    if !state.config.slide_forget || why != Some("PocketFull") {
        return Ok(false);
    }
    let pocket_usage = state
        .engine_info
        .as_ref()
        .is_some_and(|i| i.pocket_usage);
    if !pocket_usage {
        return Err(CapacityError::UsageAuditUnavailable);
    }
    slide_usage::flush(&state.slide)
        .map_err(|_| CapacityError::UsageAuditUnavailable)?;
    let facts = crate::slide_graph_delete::snapshot(&state.slide);
    let Some((at, reason)) = choose(&facts, id) else {
        return Ok(false);
    };
    slide_forget::delete(state, teacher, out, &facts, at, &reason)
        .map_err(CapacityError::Failed)?;
    let after = crate::slide_graph_delete::snapshot(&state.slide);
    let chosen = facts[at].id;
    Ok(after
        .iter()
        .find(|f| f.id == chosen)
        .is_some_and(|f| f.state == State::Deleted))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::learn::{Neuron, NeuronKey};

    fn neuron() -> Neuron {
        Neuron {
            layer: 1,
            neuron: 0,
            key: NeuronKey::Reply,
        }
    }

    /// Port-added: the least-used unpinned fact is chosen with its reason;
    /// pinned and unfinished facts are skipped.
    #[test]
    fn choose_picks_least_used_unpinned_and_words_the_reason() {
        let learned = |id: u32, uses: u64| Fact {
            id,
            state: State::Learned,
            uses,
            neurons: vec![neuron()],
            ..Fact::default()
        };
        let facts = vec![
            learned(1, 4),
            learned(2, 1),
            Fact {
                pinned: true,
                ..learned(3, 0)
            },
            Fact {
                state: State::Deleting,
                ..learned(4, 0)
            },
        ];
        let (at, reason) = choose(&facts, 5).unwrap();
        assert_eq!(at, 1);
        assert_eq!(
            reason,
            "least-used unpinned fact retired for fact 5 (uses 1)"
        );
        assert_eq!(choose(&facts[0..1], 1), None);
        assert_eq!(choose(&facts[1..2], 2), None);
        assert_eq!(choose(&[], 1), None);
    }
}
