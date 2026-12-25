//! Prepare held tokens on the lane owner, walk one matcher, then apply its
//! window on the lane owner.
//!
//! Port of `zig/src/core/lanes/grammar_window.zig` (68 lines). The timing
//! profile (`grammar_time.zig`) is not ported yet; masks and plan pruning are
//! exact.

use crate::accept;
use crate::engine::Engine;
use crate::grammar::{self, Constraint, Window};
use crate::stream::Stream;
use crate::windows::{Kind, Plan};
use crate::Error;

/// Upstream: `grammar_window.zig:8  pub const Prepared`.
pub struct Prepared {
    pub constraint: *mut Constraint,
    pub rows: Vec<u32>,
    pub parents: Vec<i32>,
    pub room: usize,
    pub forced: bool,
}

/// Upstream: `grammar_window.zig:15  pub fn prepare`.
pub fn prepare(e: &mut Engine<'_>, p: &mut Plan<'_>) -> Result<Prepared, Error> {
    let arena = e.arena();
    if p.held > 0 {
        // the held drafts (a chain or a tree, in window order) come back as host
        // tokens, grafts after them
        let held: &'static mut [u32] = arena.alloc_slice_fill_default(p.held as usize);
        let mut slices: [&mut [u32]; 1] = [held];
        if !e.backend.held_drafts(p.stream, &mut slices)? {
            return Err(Error::HeldDraftsUnreadable);
        }
        let mut tokens = Vec::with_capacity(held.len() + p.tokens.len());
        tokens.extend_from_slice(held);
        tokens.extend_from_slice(p.tokens);
        p.tokens = arena.alloc_slice_copy(&tokens);
        p.held = 0;
    }
    // Safety: the plan's stream is live under the crate invariants.
    let stream = unsafe { &*p.stream };
    let mut rows = Vec::with_capacity(1 + p.tokens.len());
    rows.push(stream.pending.expect("a round's stream holds a pending token"));
    rows.extend_from_slice(p.tokens);
    let grows = stream.drafts && p.kind != Kind::Forced && e.alone;
    let room = if grows {
        rows.len().max(e.cfg.family_width as usize)
    } else {
        rows.len()
    };
    let parents = accept::row_parents(rows.len(), p.parents);
    let Some(constraint) = stream.grammar else {
        return Err(Error::HeldDraftsUnreadable);
    };
    Ok(Prepared {
        constraint,
        rows,
        parents,
        room,
        forced: p.kind == Kind::Forced,
    })
}

/// Upstream: `grammar_window.zig:32  pub fn walk`.
pub fn walk(
    prepared: &Prepared,
    profile: &mut crate::grammar_time::Profile,
) -> Result<Window, grammar::Error> {
    // Safety: the constraint belongs to the plan's stream, live under the
    // crate invariants; the caller runs one walk per distinct constraint.
    let constraint = unsafe { &mut *prepared.constraint };
    crate::grammar_time::window(
        constraint,
        &prepared.rows,
        &prepared.parents,
        prepared.forced,
        prepared.room,
        profile,
    )
}

/// Upstream: `grammar_window.zig:35  pub fn apply`.
pub fn apply(
    e: &mut Engine<'_>,
    p: &mut Plan<'_>,
    prepared: &Prepared,
    w: Window,
) -> Result<(), Error> {
    let arena = e.arena();
    p.masks = arena.alloc_slice_copy(&w.masks);
    if w.rows.len() == prepared.rows.len() && w.extra.is_empty() {
        return Ok(());
    }
    if w.rows.len() < prepared.rows.len() {
        p.lanes = None; // the tree shape no longer matches the rows
    }
    let mut kept = vec![0u32; w.rows.len() - 1 + w.extra.len()];
    for (t, &r) in kept.iter_mut().zip(&w.rows[1..]) {
        *t = prepared.rows[r as usize];
    }
    kept[w.rows.len() - 1..].copy_from_slice(&w.extra);
    p.tokens = arena.alloc_slice_copy(&kept);
    if !w.extra.is_empty() {
        p.grammar_from = w.rows.len() as u32;
    }
    if p.parents.is_some() {
        // the grammar drafts only past a chain's last kept row (Constraint.chain),
        // so its drafts extend that chain
        let mut parents = Vec::with_capacity(kept.len());
        for i in 0..kept.len() {
            parents.push(if i + 1 < w.parents.len() {
                w.parents[i + 1] - 1
            } else {
                i as i32 - 1
            });
        }
        p.parents = if accept::is_chain(&parents) {
            None
        } else {
            Some(arena.alloc_slice_copy(&parents))
        };
    }
    if p.branch_from > 0 {
        let mut below: u32 = 0;
        for &r in &w.rows {
            below += u32::from(r < p.branch_from);
        }
        if !p.graft_recalled.is_empty() {
            // the kept rows are in window order: the grafts' sources follow them
            let flags: Vec<bool> = w.rows[below as usize..]
                .iter()
                .map(|&r| p.recall_row(r as usize))
                .collect();
            p.graft_recalled = arena.alloc_slice_copy(&flags);
        }
        p.branch_from = below;
    }
    if p.kind != Kind::Forced && w.rows.len() == 1 {
        p.kind = if w.extra.is_empty() {
            Kind::None
        } else {
            Kind::Grammar
        };
    }
    Ok(())
}

/// Upstream: `grammar_window.zig:54  pub fn constrain`.
pub fn constrain(e: &mut Engine<'_>, p: &mut Plan<'_>) -> Result<(), Error> {
    // Safety: the plan's stream grammar pointer is live under the crate invariants.
    if unsafe { (*p.stream).grammar }.is_none() {
        return Ok(());
    }
    let prepared = prepare(e, p)?;
    let stream = p.stream;
    let mut profile = crate::grammar_time::Profile::new(e.clock);
    let result = (|| {
        let w = walk(&prepared, &mut profile)?;
        apply(e, p, &prepared, w)
    })();
    crate::grammar_time::record(e, stream, &profile);
    result
}

/// A plan with a grammar, for the compact helper the stream exposes.
pub fn plan_grammar(p: &Plan<'_>) -> Option<*mut Constraint> {
    // Safety: the stream pointer is live under the crate invariants.
    unsafe { (*p.stream).grammar }
}

pub fn _unused(_: &Stream<'_>) {}
