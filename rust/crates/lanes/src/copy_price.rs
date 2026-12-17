//! A lone copy window's price parts on its stream's own timed rounds: the
//! copy's cost and the plain round it must beat.
//!
//! Port of `zig/src/core/lanes/copy_price.zig` (75 lines). The table and state
//! are reached through `Who`'s raw pointer exactly as upstream reaches them
//! through `*?State` (the crate's single-thread invariant), and the
//! allocator stays with the containers.

use crate::depth::{Rule, Who};
use crate::table::Table;
use crate::Error;

/// A copy as timed, else on the line from plain to its nearest timed copy,
/// else each row as plain's (no head step).
///
/// Upstream: `copy_price.zig:8  pub fn cost`.
///
/// # Errors
/// The rule's own refusals from `rates`.
pub fn cost(r: &mut Rule, rows: i64, who: Who) -> Result<Option<f64>, Error> {
    // Safety: who.state points into a live stream (crate invariants).
    let timed = unsafe { &mut *copies(r, who)? };
    if let Some(v) = timed.get(rows) {
        return Ok(Some(v));
    }
    let Some(base) = plain(r, who)? else {
        return Ok(None);
    };
    let n = rows as f64;
    let mut near: Option<i64> = None;
    for (at, slot) in timed.slots().iter().enumerate() {
        let d = at as i64;
        if slot.is_none() || d == 0 {
            continue;
        }
        if near.is_none() || (d - rows).abs() < (near.unwrap() - rows).abs() {
            near = Some(d);
        }
    }
    if let Some(d) = near {
        return Ok(Some(
            base + n * ((timed.get(d).unwrap() - base) / d as f64).max(0.0),
        ));
    }
    // Safety: the rule's family table outlives the rule.
    let family = unsafe { &*r.family_costs };
    let Some(one) = family.get(1) else {
        return Ok(None);
    };
    let Some(forward) = family.get(rows + 1) else {
        return Ok(None);
    };
    Ok(Some(forward + (n + 1.0) * (base - one).max(0.0)))
}

/// The plain round a copy must beat: `roundCost`'s under `plain_guard`, else
/// its model on the stream's own rounds.
///
/// Upstream: `copy_price.zig:27  pub fn plain`.
///
/// # Errors
/// The rule's own refusals from `rates`.
pub fn plain(r: &mut Rule, who: Who) -> Result<Option<f64>, Error> {
    if r.plain_guard {
        return r.round_cost(0, Some(who));
    }
    // Safety: who.state points into a live stream (crate invariants).
    let costs = unsafe { &*own_costs(r, who)? };
    Ok(own_plain(r, costs))
}

/// A lone copy round's time by its copied rows; a stream's first round stays
/// out, as in observeCost.
///
/// Upstream: `copy_price.zig:32  pub fn observeCopy`.
///
/// # Errors
/// The rule's own refusals from `rates`.
pub fn observe_copy(
    r: &mut Rule,
    rows: i64,
    ms: f64,
    initializing: bool,
    who: Who,
) -> Result<(), Error> {
    if rows <= 0 || initializing {
        return Ok(());
    }
    // Safety: who.state points into a live stream (crate invariants).
    let table = unsafe { &mut *copies(r, who)? };
    blend(r, table, rows, ms);
    // Safety: the same stream state.
    unsafe {
        (*who.state).as_mut().unwrap().copy_rounds += 1;
    }
    Ok(())
}

/// A round the head's timing keeps out of the stream's own times (no
/// plain_guard): plain's price reads it.
///
/// Upstream: `copy_price.zig:39  pub fn observeOwn`.
///
/// # Errors
/// The rule's own refusals from `rates`.
pub fn observe_own(
    r: &mut Rule,
    drafts: i64,
    ms: f64,
    initializing: bool,
    who: Who,
) -> Result<(), Error> {
    if drafts < 0 || initializing {
        return Ok(());
    }
    // Safety: who.state points into a live stream (crate invariants).
    let table = unsafe { &mut *own_costs(r, who)? };
    blend(r, table, drafts, ms);
    Ok(())
}

/// The stream's copy-price table, created on first use.
///
/// Safety: `who.state` points into a live stream (crate invariants).
///
/// Upstream: `copy_price.zig:44  fn copies`.
fn copies(r: &mut Rule, who: Who) -> Result<*mut Table, Error> {
    r.rates(who)?;
    // Safety: who.state points into a live stream (crate invariants).
    let st = unsafe { (*who.state).as_mut().unwrap() };
    if st.copy_ms.is_none() {
        st.copy_ms = Some(Table::new());
    }
    Ok(st.copy_ms.as_mut().unwrap())
}

/// The stream's own-round table, created on first use.
///
/// Safety: `who.state` points into a live stream (crate invariants).
///
/// Upstream: `copy_price.zig:51  fn ownCosts`.
fn own_costs(r: &mut Rule, who: Who) -> Result<*mut Table, Error> {
    r.rates(who)?;
    // Safety: who.state points into a live stream (crate invariants).
    let st = unsafe { (*who.state).as_mut().unwrap() };
    if st.ms.is_none() {
        st.ms = Some(Table::new());
    }
    Ok(st.ms.as_mut().unwrap())
}

/// Blend a new measurement into a slot at the rule's cost rate.
///
/// Upstream: `copy_price.zig:58  fn blend`.
fn blend(r: &Rule, table: &mut Table, drafts: i64, ms: f64) {
    let before = table.get(drafts);
    table.put(
        drafts,
        match before {
            Some(b) => b + r.k.cost_rate * (ms - b),
            None => ms,
        },
    );
}

/// Copy-only plain's old own-table floor model; the shared `Rule.roundCost`
/// stays unchanged.
///
/// Upstream: `copy_price.zig:64  fn ownPlain`.
fn own_plain(r: &Rule, table: &Table) -> Option<f64> {
    if let Some(v) = table.get(0) {
        return Some(v);
    }
    // Safety: the rule's family table outlives the rule.
    let family = unsafe { &*r.family_costs };
    let forward = family.get(1)?;
    let mut least: Option<f64> = None;
    for (d, slot) in table.slots().iter().enumerate() {
        let Some(ms) = slot else { continue };
        let Some(fc) = family.get(d as i64 + 1) else {
            continue;
        };
        let beyond = (ms - fc - r.mtp_step_ms * d as f64) / (d as f64 + 1.0);
        least = Some(match least {
            Some(l) => {
                if beyond < l {
                    beyond
                } else {
                    l
                }
            }
            None => beyond,
        });
    }
    Some(forward + least.unwrap_or(0.0).max(0.0))
}
