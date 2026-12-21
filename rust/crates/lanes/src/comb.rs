//! A drafter chain with one runner-up leaf per depth; target verification
//! owns every accepted token.
//!
//! Port of `zig/src/core/lanes/comb.zig` (76 lines). The allocator and its
//! allocation-failure walk are gone: the tree owns its vectors.

use crate::accept::Tree;

/// Why a comb plan was refused.
///
/// Upstream: `comb.zig:6  pub fn plan`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    CombRowCount,
    CombTooLarge,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::CombRowCount => "CombRowCount",
            Error::CombTooLarge => "CombTooLarge",
        })
    }
}

impl std::error::Error for Error {}

/// Draft parents exclude the pending row, as in the backend's tree; the
/// caller owns both returned slices.
///
/// Upstream: `comb.zig:6  pub fn plan`.
///
/// # Errors
/// [`Error::CombRowCount`] when the two chains differ in length, and
/// [`Error::CombTooLarge`] when the spine or the plan passes `i32`.
pub fn plan(chain: &[u32], second: &[u32], budget: usize) -> Result<Tree, Error> {
    if chain.len() != second.len() {
        return Err(Error::CombRowCount);
    }
    let spine = chain.len().min(budget);
    if spine > i32::MAX as usize {
        return Err(Error::CombTooLarge);
    }
    let mut leaves: usize = 0;
    for (first, other) in chain[..spine].iter().zip(&second[..spine]) {
        if first != other && leaves < budget - spine {
            leaves += 1;
        }
    }
    let count = spine.checked_add(leaves).ok_or(Error::CombTooLarge)?;
    if count > i32::MAX as usize {
        return Err(Error::CombTooLarge);
    }
    let mut tokens = vec![0u32; count];
    let mut parents = vec![0i32; count];
    tokens[..spine].copy_from_slice(&chain[..spine]);
    for (depth, p) in parents[..spine].iter_mut().enumerate() {
        *p = depth as i32 - 1;
    }
    let mut at = spine;
    for (depth, (first, other)) in chain[..spine].iter().zip(&second[..spine]).enumerate() {
        if at == count {
            break;
        }
        if first == other {
            continue;
        }
        tokens[at] = *other;
        parents[at] = depth as i32 - 1;
        at += 1;
    }
    Ok(Tree { tokens, parents })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accept;

    /// Upstream: `comb.zig:32  test "comb: the full spine precedes runner-up
    /// leaves with the same context"`.
    #[test]
    fn the_full_spine_precedes_runner_up_leaves_with_the_same_context() {
        let tree = plan(&[10, 20, 30], &[11, 21, 31], 6).unwrap();
        assert_eq!(tree.tokens, [10, 20, 30, 11, 21, 31]);
        assert_eq!(tree.parents, [-1, 0, 1, -1, 0, 1]);
        for (row, p) in tree.parents.iter().enumerate() {
            assert!(*p < row as i32);
        }
    }

    /// Upstream: `comb.zig:42  test "comb: every budget keeps a parent-closed
    /// spine and never repeats a sibling"`.
    #[test]
    fn every_budget_keeps_a_parent_closed_spine_and_never_repeats_a_sibling() {
        for budget in 0..9 {
            let tree = plan(&[10, 20, 30], &[10, 21, 31], budget).unwrap();
            assert_eq!(tree.tokens.len(), budget.min(5));
            let spine = budget.min(3);
            assert_eq!(&tree.tokens[..spine], &[10, 20, 30][..spine]);
            let clean = accept::sanitize_tree(&tree.tokens, &tree.parents, budget);
            assert_eq!(tree.tokens, clean.tokens);
            assert_eq!(tree.parents, clean.parents);
        }
        assert_eq!(plan(&[1], &[], 0).unwrap_err(), Error::CombRowCount);
        let empty = plan(&[], &[], 100).unwrap();
        assert_eq!(empty.tokens.len(), 0);
    }
}
