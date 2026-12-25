//! An optional row policy in place of `windows.allocate`: a family's own depth
//! rule trims drafts.
//!
//! Port of `zig/src/core/lanes/trim.zig` (72 lines). Upstream's pointer vtable
//! is the [`Trim`] trait; its arena-allocated slices become owned `Vec`s.

use crate::stream::Stream;
use crate::Error;

/// One planned window as the policy sees it.
///
/// Upstream: `trim.zig:6  pub const Window`.
pub struct Window {
    pub stream: *mut Stream<'static>,
    /// head drafts the policy may trim; every other window runs whole
    pub drafted: bool,
    /// rows as planned, the pending row included
    pub rows: u32,
    /// the drafts' parents for a tree (null: a chain)
    pub parents: Option<&'static [i32]>,
}

/// What a window keeps: its first `count` drafts, or the listed drafts
/// (ascending, each one's parent listed).
///
/// Upstream: `trim.zig:16  pub const Choice`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Choice {
    pub count: u32,
    pub nodes: Option<Vec<u32>>,
}

/// A committed window: its rows, the accepted path (row 0 first) and the
/// target's choice after the path's last row.
///
/// Upstream: `trim.zig:19  pub const Commit`.
pub struct Commit<'a> {
    pub stream: *mut Stream<'static>,
    pub drafted: bool,
    pub rows: u32,
    /// each row's parent row (row 0: -1) for a tree; null for a chain
    pub parents: Option<&'a [i32]>,
    pub path: &'a [u32],
    pub bonus: u32,
}

/// Upstream: `trim.zig:28  pub const Trim`.
pub trait Trim {
    /// Each window's drafts for this round; `alone`: the round's only window.
    ///
    /// Upstream: `trim.zig:30  choose`.
    fn choose(
        &mut self,
        windows: &[Window],
        alone: bool,
        out: &mut [Choice],
    ) -> Result<(), Error>;

    /// Every window's commit, in plan order (a shared round's windows one after the other).
    ///
    /// Upstream: `trim.zig:32  commit`.
    fn commit(&mut self, c: Commit<'_>) -> Result<(), Error>;
}

/// The listed drafts of a tree, re-indexed among themselves (parents -1: the
/// pending row).
///
/// Upstream: `trim.zig:43  pub const Sub`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sub {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
}

/// Upstream: `trim.zig:46  pub fn select`.
pub fn select(tokens: &[u32], parents: &[i32], nodes: &[u32]) -> Result<Sub, Error> {
    let mut at = vec![-1i32; tokens.len()];
    let mut out_t = Vec::with_capacity(nodes.len());
    let mut out_p = Vec::with_capacity(nodes.len());
    for (i, &n) in nodes.iter().enumerate() {
        let n = n as usize;
        let q = parents[n];
        if q >= 0 && at[q as usize] < 0 {
            return Err(Error::ParentNotKept);
        }
        at[n] = i as i32;
        out_t.push(tokens[n]);
        out_p.push(if q < 0 { -1 } else { at[q as usize] });
    }
    Ok(Sub {
        tokens: out_t,
        parents: out_p,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `trim.zig:58` test "select keeps listed drafts with their parents
    /// re-indexed".
    #[test]
    fn select_keeps_listed_drafts_with_their_parents_re_indexed() {
        // chain 10 11 12, sibling 20 (on the pending row) with child 21
        let s = select(&[10, 11, 12, 20, 21], &[-1, 0, 1, -1, 3], &[0, 3, 4]).unwrap();
        assert_eq!(s.tokens, [10, 20, 21]);
        assert_eq!(s.parents, [-1, -1, 1]);
        assert_eq!(
            select(&[10, 11], &[-1, 0], &[1]),
            Err(Error::ParentNotKept)
        );
    }
}
