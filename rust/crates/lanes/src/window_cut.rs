//! Keep a window's held prefix, host drafts and graft metadata in the same row
//! numbering after a cut.
//!
//! Port of `zig/src/core/lanes/window_cut.zig` (48 lines). The Zig `anytype`
//! plan becomes `windows::Plan`; arena-owned slices use the engine's `Bump`.

use crate::accept;
use crate::windows::Plan;
use bumpalo::Bump;

/// Upstream: `window_cut.zig:4  pub fn prefix`.
pub fn prefix(arena: &'static Bump, p: &mut Plan<'_>, count: u32) {
    if count >= p.count() as u32 {
        return;
    }
    if count == 0 {
        p.kind = crate::windows::Kind::None;
        p.held = 0;
        p.tokens = &[];
        p.parents = None;
        p.lanes = None;
    } else if let Some(parents) = p.parents {
        let drafts: Vec<u32> = if p.held == 0 {
            p.tokens.to_vec()
        } else {
            let mut all = vec![0u32; p.held as usize];
            all.extend_from_slice(p.tokens);
            all
        };
        let tree = accept::sanitize_tree(&drafts, parents, count as usize);
        p.held = p.held.min(tree.tokens.len() as u32);
        p.tokens = arena.alloc_slice_copy(&tree.tokens[p.held as usize..]);
        p.parents = Some(arena.alloc_slice_copy(&tree.parents));
    } else if p.held > 0 {
        p.held = count;
    } else {
        p.tokens = &p.tokens[..count as usize];
    }
    if p.branch_from > p.count() as u32 {
        p.branch_from = 0;
    }
    let grafts = if p.branch_from > 0 {
        p.count() + 1 - p.branch_from as usize
    } else {
        0
    };
    let keep = grafts.min(p.graft_recalled.len());
    p.graft_recalled = &p.graft_recalled[..keep];
}

/// Upstream: `window_cut.zig:34  pub fn selected`.
pub fn selected(arena: &'static Bump, p: &mut Plan<'_>, nodes: &[u32]) {
    if p.branch_from == 0 {
        return;
    }
    let mut first: u32 = 0;
    let mut grafts: usize = 0;
    for (i, &n) in nodes.iter().enumerate() {
        if n + 1 >= p.branch_from {
            if first == 0 {
                first = (i + 1) as u32;
            }
            grafts += 1;
        }
    }
    if !p.graft_recalled.is_empty() {
        let mut flags = Vec::with_capacity(grafts);
        for &n in nodes {
            if n + 1 >= p.branch_from {
                flags.push(p.recall_row((n + 1) as usize));
            }
        }
        p.graft_recalled = arena.alloc_slice_copy(&flags);
    }
    p.branch_from = first;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::{Spec, Stream};
    use crate::windows::Kind;

    fn plan<'s>(s: &'s mut Stream<'_>, tokens: &'static [u32], parents: Option<&'static [i32]>) -> Plan<'s> {
        // Safety: the plan borrows the stream for the test's scope.
        let stream: *mut Stream<'s> =
            unsafe { std::mem::transmute::<*mut Stream<'_>, *mut Stream<'s>>(s as *mut Stream<'_>) };
        Plan {
            stream,
            position: 1,
            kind: Kind::Head,
            held: 0,
            cost_probe_rows: None,
            probe_rows: None,
            tokens,
            forced: &[],
            parents,
            branch_from: 3,
            tried: false,
            recalled: false,
            lanes: None,
            masks: &[],
            context_copy: false,
            copy_trusted: true,
            deferred_copy: &[],
            grammar_from: 0,
            graft_recalled: &[true, false],
        }
    }

    /// Port-added: a chain keeps its prefix and its graft flags shrink with the tail.
    #[test]
    fn a_chain_prefix_keeps_the_row_numbering_and_shrinks_graft_flags() {
        let arena: &'static Bump = Box::leak(Box::new(Bump::new()));
        let mut s = Stream::init(Spec::new("s", &[1], 8));
        let mut p = plan(&mut s, &[5, 6, 7, 8], None);
        prefix(arena, &mut p, 2);
        assert_eq!(p.tokens, &[5, 6]);
        // the graft branch started past the cut count, so it clears
        assert_eq!(p.branch_from, 0);
        assert_eq!(p.graft_recalled.len(), 0);
        prefix(arena, &mut p, 0);
        assert_eq!(p.kind, Kind::None);
        assert!(p.tokens.is_empty());
        assert!(p.parents.is_none());
    }

    /// Port-added: a tree prefix sanitizes orphans and re-indexes parents; selection
    /// keeps only listed nodes under their kept parents.
    #[test]
    fn a_tree_prefix_sanitizes_and_selection_reindexes_its_nodes() {
        let arena: &'static Bump = Box::leak(Box::new(Bump::new()));
        let mut s = Stream::init(Spec::new("s", &[1], 8));
        let mut p = plan(&mut s, &[10, 11, 12, 20], Some(&[-1, 0, 1, 5]));
        prefix(arena, &mut p, 3);
        assert_eq!(p.tokens, &[10, 11, 12]);
        assert_eq!(p.parents, Some(&[-1i32, 0, 1][..]));
        // selected keeps nodes 0 and 2 (node 2's parent 1 is not kept) -> ParentNotKept
        assert_eq!(
            crate::trim::select(&[10, 11, 12], &[-1, 0, 1], &[0, 2]).unwrap_err(),
            crate::Error::ParentNotKept
        );
    }

    /// Port-added: selecting grafts keeps the first graft's index and Recall flags.
    #[test]
    fn selected_reindexes_grafts_and_recall_flags() {
        let arena: &'static Bump = Box::leak(Box::new(Bump::new()));
        let mut s = Stream::init(Spec::new("s", &[1], 8));
        let mut p = plan(&mut s, &[4, 1, 5, 7, 8, 9], Some(&[-1, 0, 1, 2, 0, 4]));
        p.graft_recalled = &[false, true, false];
        selected(arena, &mut p, &[0, 4, 5]);
        assert_eq!(p.branch_from, 2);
        assert_eq!(p.graft_recalled, &[false, false]);
    }
}
