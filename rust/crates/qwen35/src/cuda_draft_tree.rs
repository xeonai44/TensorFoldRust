//! The CUDA drafter's drafts: lanes' shared walker
//! (`core/lanes/draft_tree.zig`) under the engine's window.
//!
//! Port of `zig/src/families/qwen3_5/cuda_draft_tree.zig` (34 lines; inline
//! walk `:30`).
//!
//! Labelled adaptations: the walker and its types are the already-ported
//! `tensorfold_lanes::draft_tree` (`lanes_of` instead of Zig's `lanesOf`);
//! `grow`, `grow_traced` borrow `&Candidates` as the lanes port does;
//! `nodes` returns the port's `Error` for the environment refusal
//! (`InvalidEnvironment`) or walker error (`Lanes`).

use tensorfold_core::environment_read;
pub use tensorfold_lanes::draft_tree::{Candidates, GrowNode, GrowTrace, Landing, chain, lanes_of};

/// The engine's draft window (`cuda_engine.most_window` = `cuda_round.zig:8`).
const ENGINE_WINDOW: usize = crate::cuda_mtp_memory::MOST_WINDOW_ROWS;

/// The draft-tree wrapper's refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
    Lanes(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidEnvironment => f.write_str("InvalidEnvironment"),
            Error::Lanes(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for Error {}

/// A grown tree's nodes at most: walker.nodes under the engine's window, 0
/// under `TF_NO_TREES` (`cuda_draft_tree.zig:15 nodes`).
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed `TF_NO_TREES`, or
/// [`Error::Lanes`] from `TF_DRAFT_NODES`.
pub fn nodes() -> Result<usize, Error> {
    let no_trees = environment_read::read::<bool>("TF_NO_TREES", false)
        .map_err(|_| Error::InvalidEnvironment)?;
    tensorfold_lanes::draft_tree::nodes(ENGINE_WINDOW, no_trees)
        .map_err(|e| Error::Lanes(e.to_string()))
}

/// `walker.grow` under the engine's window (`cuda_draft_tree.zig:20 grow`).
#[allow(clippy::too_many_arguments)]
pub fn grow(
    c: &Candidates<'_>,
    pending: u32,
    rows: usize,
    most: usize,
    tokens: &mut [u32],
    parents: &mut [i32],
    own: &mut [f64],
) -> usize {
    tensorfold_lanes::draft_tree::grow::<ENGINE_WINDOW>(
        c, pending, rows, most, tokens, parents, own,
    )
}

/// Select the traced specialization once per round, or ordinary grow when
/// tracing is off (`cuda_draft_tree.zig:25 growTraced`).
#[allow(clippy::too_many_arguments)]
pub fn grow_traced(
    c: &Candidates<'_>,
    pending: u32,
    rows: usize,
    most: usize,
    tokens: &mut [u32],
    parents: &mut [i32],
    own: &mut [f64],
    trace: Option<&mut GrowTrace<'_>>,
) -> usize {
    if let Some(trace) = trace {
        return tensorfold_lanes::draft_tree::grow_traced::<ENGINE_WINDOW>(
            c, pending, rows, most, tokens, parents, own, trace,
        );
    }
    grow(c, pending, rows, most, tokens, parents, own)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_draft_tree.zig:30  test "TF_NO_TREES: the platform parses unset, valid and malformed text"`.
    #[test]
    fn tf_no_trees_parses_unset_valid_and_malformed_text() {
        assert_eq!(environment_read::parse("TF_NO_TREES", None), Ok(None));
        assert_eq!(
            environment_read::parse("TF_NO_TREES", Some("1")),
            Ok(Some(1))
        );
        assert!(environment_read::parse("TF_NO_TREES", Some("on")).is_err());
    }
}
