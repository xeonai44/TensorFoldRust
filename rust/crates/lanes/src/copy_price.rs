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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::depth::{Constants, State};

    const EPS: f64 = 1e-9;

    /// The forwards as timed at load on a short scratch context: 5 ms plus 0.2
    /// ms a row.
    fn startup() -> Table {
        let mut t = Table::new();
        for w in 1..=16i64 {
            t.put(w, 5.0 + 0.2 * w as f64);
        }
        t
    }

    fn rule(forwards: &Table, plain_guard: bool) -> Rule {
        let mut r = Rule::new(
            Constants::default(),
            &[0.8],
            4,
            forwards as *const Table,
            forwards as *const Table,
            0.5,
            plain_guard,
            false,
            32,
        );
        r.copy_guard = true;
        r
    }

    fn who(state: &mut Option<State>) -> Who {
        Who {
            state,
            sampled: false,
            draft_room: 100,
            finished: false,
            forced: false,
            granted: None,
            gain: None,
            grant_short: false,
            lone: false,
            stream: None,
        }
    }

    /// A plain round of `ms` into the stream's own times, as the round loop
    /// records it with or without plain_guard.
    fn time_plain(r: &mut Rule, ms: f64, who: Who) {
        if r.plain_guard {
            r.observe_cost(0, ms, false, Some(who)).unwrap();
        } else {
            observe_own(r, 0, ms, false, who).unwrap();
        }
    }

    fn approx(actual: Option<f64>, expected: f64) {
        let actual = actual.expect("a price");
        assert!(
            (actual - expected).abs() < EPS,
            "expected {expected}, got {actual}"
        );
    }

    /// Mirrors `copy_price_test.zig:27` test "copy price: before any copy is
    /// timed, each of its n + 1 rows costs a forward row plus plain's excess".
    #[test]
    fn before_any_copy_is_timed_each_of_its_n_plus_1_rows_costs_a_forward_row_plus_plains_excess() {
        let forwards = startup();
        for plain_guard in [true, false] {
            let mut r = rule(&forwards, plain_guard);
            let mut st: Option<State> = None;
            let who = who(&mut st);
            // nothing timed: plain is its forward, and a copy is its own forward
            approx(plain(&mut r, who).unwrap(), 5.2);
            approx(cost(&mut r, 3, who).unwrap(), forwards.get(4).unwrap());
            // a 90 ms plain round: 84.8 ms past its forward, paid by each of the copy's n + 1 rows
            time_plain(&mut r, 90.0, who);
            approx(plain(&mut r, who).unwrap(), 90.0);
            approx(
                cost(&mut r, 3, who).unwrap(),
                forwards.get(4).unwrap() + 4.0 * (90.0 - 5.2),
            );
            approx(
                cost(&mut r, 15, who).unwrap(),
                forwards.get(16).unwrap() + 16.0 * (90.0 - 5.2),
            );
            assert_eq!(cost(&mut r, 16, who).unwrap(), None); // past the forwards timed at load
        }
    }

    /// Mirrors `copy_price_test.zig:48` test "copy price: a timed width as
    /// timed, others on the line from plain to the nearest timed copy".
    #[test]
    fn a_timed_width_as_timed_others_on_the_line_from_plain_to_the_nearest_timed_copy() {
        let forwards = startup();
        for plain_guard in [true, false] {
            let mut r = rule(&forwards, plain_guard);
            let mut st: Option<State> = None;
            let who = who(&mut st);
            time_plain(&mut r, 90.0, who);
            observe_copy(&mut r, 3, 250.0, false, who).unwrap();
            observe_copy(&mut r, 15, 690.0, false, who).unwrap();
            observe_copy(&mut r, 7, 999.0, true, who).unwrap(); // a stream's first round stays out
            approx(cost(&mut r, 3, who).unwrap(), 250.0);
            approx(cost(&mut r, 15, who).unwrap(), 690.0);
            approx(cost(&mut r, 5, who).unwrap(), 90.0 + 5.0 * 160.0 / 3.0); // nearest: 3
            approx(cost(&mut r, 12, who).unwrap(), 90.0 + 12.0 * 40.0); // nearest: 15
            approx(cost(&mut r, 9, who).unwrap(), 90.0 + 9.0 * 160.0 / 3.0); // a tie: the narrower
            // a timed copy repeats into a blend of its times (cost_rate), as head rounds do
            observe_copy(&mut r, 3, 350.0, false, who).unwrap();
            approx(
                cost(&mut r, 3, who).unwrap(),
                250.0 + r.k.cost_rate * 100.0,
            );
        }
    }

    /// Mirrors `copy_price_test.zig:72` test "copy price: a timed copy cheaper
    /// than plain leaves no negative row cost".
    #[test]
    fn a_timed_copy_cheaper_than_plain_leaves_no_negative_row_cost() {
        let forwards = startup();
        let mut r = rule(&forwards, true);
        let mut st: Option<State> = None;
        let who = who(&mut st);
        time_plain(&mut r, 90.0, who);
        observe_copy(&mut r, 2, 80.0, false, who).unwrap();
        approx(cost(&mut r, 4, who).unwrap(), 90.0);
    }

    /// Mirrors `copy_price_test.zig:85` test "copy price: without plain_guard,
    /// plain is roundCost's model on the stream's own head rounds".
    #[test]
    fn without_plain_guard_plain_is_round_costs_model_on_the_streams_own_head_rounds() {
        let forwards = startup();
        let mut r = rule(&forwards, false);
        let mut st: Option<State> = None;
        let who = who(&mut st);
        // two rows of a 1-draft head round took 130 ms: 62 ms a row past its forward and head step
        observe_own(&mut r, 1, 130.0, false, who).unwrap();
        approx(
            plain(&mut r, who).unwrap(),
            5.2 + (130.0 - 5.4 - 0.5) / 2.0,
        );
        // the head's own prices do not read them: they stay on the rule's greedy rounds without plain_guard
        approx(
            r.round_cost(1, Some(who)).unwrap(),
            forwards.get(2).unwrap() + 0.5,
        );
    }
}
