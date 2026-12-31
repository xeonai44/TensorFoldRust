//! A copy prefix's expected tokens per millisecond; no shared or model-drafter
//! depth selection.
//!
//! Port of `zig/src/core/lanes/copy_rule.zig` (53 lines). The stream state is
//! reached through `Who`'s raw pointer exactly as upstream reaches it through
//! `*?State`, under the crate's single-thread invariant.

use crate::Error;
use crate::copy_price as price;
use crate::depth::{Rule, Who};

/// The rows a copy prefix should verify: the depth with the best expected
/// tokens a millisecond, or a probe when plain rounds have gone unpriced for
/// `depth_probe_every` rounds.
///
/// Upstream: `copy_rule.zig:6  pub fn rows`.
///
/// # Errors
/// [`Error::EmptyCopyChances`] when pricing is on and no chances were given,
/// and the price's own refusals from `rates`.
pub fn rows(r: &mut Rule, who: Who, chances: &[f64], most: i64, take: bool) -> Result<i64, Error> {
    // Safety: the rule's family table outlives it.
    if most <= 0 || !r.copy_guard || unsafe { &*r.family_costs }.is_empty() {
        return Ok(most);
    }
    if chances.is_empty() {
        return Err(Error::EmptyCopyChances);
    }
    let Some(plain) = price::plain(r, who)? else {
        return Ok(most);
    };
    let mut best: i64 = 1;
    let mut best_rate: f64 = -1.0;
    if plain != 0.0 {
        best = 0;
        best_rate = r.k.plain_margin / plain;
    }
    let mut drafted: i64 = 1;
    let mut drafted_rate: f64 = -1.0;
    let mut expected: f64 = 1.0;
    let mut run: f64 = 1.0;
    let mut d: i64 = 1;
    while d <= most {
        let Some(cost) = price::cost(r, d, who)? else {
            break;
        };
        if cost == 0.0 || !cost.is_finite() {
            return Ok(most);
        }
        let at = (d - 1) as usize;
        run *= if at < chances.len() {
            chances[at]
        } else {
            chances[chances.len() - 1]
        };
        expected += run;
        let rate = expected / cost;
        if rate > best_rate {
            best = d;
            best_rate = rate;
        }
        if rate > drafted_rate {
            drafted = d;
            drafted_rate = rate;
        }
        d += 1;
    }
    // Safety: who.state points into a live stream (crate invariants).
    let st = unsafe { (*who.state).as_mut().unwrap() };
    if best > 0 {
        if take {
            st.copy_plain = Some(0);
            st.copy_wait = Some(r.k.depth_probe_every);
        }
        return Ok(best);
    }
    let next = st.copy_plain.unwrap_or(0) + 1;
    let wait = st.copy_wait.unwrap_or(r.k.depth_probe_every);
    let probe = next >= wait;
    if take {
        st.copy_plain = if probe { Some(0) } else { Some(next) };
        if probe {
            st.copy_wait = Some((2 * wait).min(r.k.plain_wait_most));
        }
    }
    Ok(if probe { drafted } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::FixedClock;
    use crate::config::{Config, Cost, Model};
    use crate::depth::{Constants, State};
    use crate::engine::Engine;
    use crate::fake::Fake;
    use crate::stream::{Spec, Stream};
    use crate::table::Table;
    use crate::windows::{self, Kind, Plan};

    const COPIED: [u32; 7] = [5, 6, 7, 8, 9, 10, 11];

    /// The copy rows allocation grants each of four streams' seven-row copy
    /// windows in one shared round (`copied_rate_test.zig:14`).
    fn granted(e: &mut Engine<'_>, streams: &mut [Box<Stream<'_>>], out: &mut [usize]) {
        e.reset_arena();
        let mut plans: Vec<Plan<'_>> = streams
            .iter_mut()
            .map(|s| {
                let position = s.context.len() as u64;
                let stream: *mut Stream<'_> = &mut **s;
                Plan {
                    stream,
                    position,
                    kind: Kind::Copy,
                    held: 0,
                    cost_probe_rows: None,
                    probe_rows: None,
                    tokens: &COPIED,
                    forced: &[],
                    parents: None,
                    branch_from: 0,
                    tried: false,
                    recalled: false,
                    lanes: None,
                    masks: &[],
                    context_copy: false,
                    copy_trusted: true,
                    deferred_copy: &[],
                    grammar_from: 0,
                    graft_recalled: &[],
                }
            })
            .collect();
        windows::allocate(e, &mut plans).unwrap();
        for (p, o) in plans.iter().zip(out.iter_mut()) {
            *o = p.count();
        }
    }

    /// A stream's state and the `Who` that reaches it.
    fn who(state: &mut Option<State>) -> Who {
        Who {
            state,
            sampled: false,
            draft_room: 0,
            finished: false,
            forced: false,
            granted: None,
            gain: None,
            grant_short: false,
            lone: false,
            stream: None,
        }
    }

    /// The guard switch: no copy guard keeps every row, and with it no chances refuse.
    #[test]
    fn the_guard_switch_keeps_every_row_and_empty_chances_refuse() {
        let mut costs = Table::new();
        costs.put(1, 10.0);
        let mut rule = Rule::new(
            Constants::default(),
            &[0.5],
            1,
            &costs,
            &costs,
            0.5,
            false,
            true,
            8,
        );
        let mut state: Option<State> = None;
        assert_eq!(rows(&mut rule, who(&mut state), &[], 7, false), Ok(7));
        rule.copy_guard = true;
        assert_eq!(
            rows(&mut rule, who(&mut state), &[], 7, false),
            Err(Error::EmptyCopyChances)
        );
    }

    /// Mirrors `copied_rate_test.zig:22` test "own_copy_rates: copies that keep
    /// breaking are cut, by source; without it every copy is priced at
    /// copy_rate".
    #[test]
    fn copies_that_keep_breaking_are_cut_by_source_and_without_it_every_copy_is_priced_at_copy_rate()
     {
        // plain rows 10 ms, 0.6 ms a row past four: seven copy rows a stream
        // pay at the prior, not landing 1 a copy
        let costs: Vec<Cost> = (1..=32u32)
            .map(|r| Cost {
                width: r,
                ms: 10.0 + 0.6 * (r.max(4) - 4) as f64,
            })
            .collect();
        for own in [false, true] {
            let cfg = Config::new(
                &Model {
                    exact_width: 16,
                    hidden_rows: true,
                    window_costs: &costs,
                    batch_rows: 32,
                    own_copy_rates: own,
                    ..Model::default()
                },
                16,
                15,
            )
            .unwrap();
            let mut target = Fake::new();
            let mut clock = FixedClock::default();
            let mut e = Engine::init(&cfg, &mut target, &mut clock);
            let mut streams: Vec<Box<Stream<'_>>> = (0..4)
                .map(|_| {
                    Box::new(Stream::init(Spec {
                        drafts: true,
                        ..Spec::new("copied", &[1, 2], 64)
                    }))
                })
                .collect();
            let mut rows = [0usize; 4];
            granted(&mut e, &mut streams, &mut rows);
            assert_eq!(rows, [7, 7, 7, 7]);
            // stream 0's context copies land one row of seven
            for _ in 0..8 {
                windows::observe_copied(&e, &mut streams[0], false, 1, 7);
            }
            granted(&mut e, &mut streams, &mut rows);
            if own {
                assert!(rows[0] <= 1);
                assert_eq!(&rows[1..], &[7, 7, 7]);
                assert!(windows::copied_rate(&e, &mut streams[0], false) < 0.6);
                // Recall's keep theirs
                assert!(
                    (windows::copied_rate(&e, &mut streams[0], true) - cfg.copy_rate).abs() < 1e-12
                );
            } else {
                assert_eq!(rows, [7, 7, 7, 7]);
                // no history kept
                assert_eq!(streams[0].copied_landed[0], -1.0);
            }
        }
    }
}
