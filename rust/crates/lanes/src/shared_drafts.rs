//! Price next-round head rows before proposing, retaining the last full node
//! prices through zero-grant rounds.
//!
//! Port of `zig/src/core/lanes/shared_drafts.zig` (243 lines, including its
//! four inline tests).

use crate::allocate;
use crate::depth::{self, Who};
use crate::engine::Engine;
use crate::windows::{self, Plan};
use crate::Error;

/// Copy lookups may advance a proposer's backoff; the reservation loop, not
/// this depth cap, asks it once.
fn no_copy(_: *mut core::ffi::c_void, _: *mut Who) -> bool {
    false
}

struct Limits {
    /// By plan: the most drafts the rule lets a head stream reserve.
    depths: Vec<u32>,
    /// By head: its last verified grant, repriced by `pay_reserved` to the rows
    /// reserved now.
    who: Vec<Who>,
}

/// What the depth rule lets each head stream reserve; `out` is its scratch,
/// `budgets` overwrites it.
fn cost_limits(
    e: &mut Engine<'_>,
    plans: &[Plan<'_>],
    heads: &[usize],
    sampled: bool,
    out: &mut [i64],
) -> Result<Option<Limits>, Error> {
    if !e.cfg.granted_depth && !e.cfg.limit_shared_drafts {
        return Ok(None);
    }
    let mut who = Vec::with_capacity(heads.len());
    for &i in heads {
        // Safety: the plan's stream is live under the crate invariants.
        who.push(unsafe { windows::who(plans[i].stream) });
    }
    let mut unused: u8 = 0;
    let probe = depth::Probe {
        ptr: &mut unused as *mut u8 as *mut core::ffi::c_void,
        copy: no_copy,
    };
    if e.cfg.granted_depth {
        for (w, d) in who.iter().zip(out.iter_mut()) {
            *d = e.rule.head_depth(w, None, probe)?;
        }
    } else if e.cfg.plain_guard {
        e.rule.budgets_for(&who, probe, sampled, out, plans.len())?;
    } else {
        e.rule.budgets(&who, probe, sampled, out)?;
    }
    let mut limits = vec![e.cfg.most_drafts; plans.len()];
    for (&i, &d) in heads.iter().zip(out.iter()) {
        limits[i] = d.max(0) as u32;
    }
    Ok(Some(Limits {
        depths: limits,
        who,
    }))
}

/// Price only reserved holds; a historical zero-grant probe survives only if it
/// received fresh rows.
fn pay_reserved(
    e: &mut Engine<'_>,
    who: &mut [Who],
    probs: &[&[f64]],
    heads: &[usize],
    sampled: bool,
    out: &mut [i64],
) -> Result<(), Error> {
    depth::Rule::cap_pass(out, e.rule.batch_rows);
    if e.rule.k.hold_costs.is_empty() {
        return Ok(());
    }
    for ((w, &i), d) in who.iter_mut().zip(heads.iter()).zip(out.iter()) {
        let Some(last) = w.granted else {
            continue;
        };
        if last == 0 || *d <= 0 {
            continue;
        }
        let kept: u32 = (i64::from(last)).min(*d) as u32;
        w.granted = Some(kept);
        let mut gain = 0.0;
        for chance in &probs[i][..(kept as usize).min(probs[i].len())] {
            gain += *chance;
        }
        w.gain = Some(gain);
    }
    if e.cfg.plain_guard {
        e.rule.pay_holds_for(who, sampled, out, probs.len())
    } else {
        e.rule.pay_holds(who, sampled, out)
    }
}

/// A drafter's timed hold pass under a legacy cap: each head's reserved depth is
/// the hold the rule prices.
fn pay_pass(
    e: &mut Engine<'_>,
    who: &mut [Who],
    probs: &[&[f64]],
    heads: &[usize],
    sampled: bool,
    out: &mut [i64],
) -> Result<(), Error> {
    for ((w, &i), d) in who.iter_mut().zip(heads.iter()).zip(out.iter()) {
        if *d <= 0 {
            continue;
        }
        let kept: usize = (*d).min(probs[i].len() as i64) as usize;
        w.granted = Some(kept as u32);
        let mut gain = 0.0;
        for chance in &probs[i][..kept] {
            gain += *chance;
        }
        w.gain = Some(gain);
    }
    if e.cfg.plain_guard {
        e.rule.pay_holds_for(who, sampled, out, probs.len())
    } else {
        e.rule.pay_holds(who, sampled, out)
    }
}

/// Price each head stream's next rows before proposing; `out` is per head.
///
/// Upstream: `shared_drafts.zig:9  pub fn budgets`.
pub fn budgets(
    e: &mut Engine<'_>,
    plans: &[Plan<'_>],
    heads: &[usize],
    out: &mut [i64],
) -> Result<(), Error> {
    let sampled = windows::any_sampled(plans);
    let limits = cost_limits(e, plans, heads, sampled, out)?;
    let mut fixed = vec![0u32; plans.len()];
    let mut owned: Vec<Vec<f64>> = vec![Vec::new(); plans.len()];
    let mut neural = vec![false; plans.len()];
    let mut live: usize = 0;
    for (i, p) in plans.iter().enumerate() {
        // Safety: the plan's stream is live under the crate invariants.
        let (finished, paused, force_len, drafts, draft_room) = unsafe {
            let s = &*p.stream;
            (
                s.finished,
                s.paused,
                s.force.len(),
                s.drafts,
                s.draft_room(),
            )
        };
        fixed[i] = u32::from(!finished && !paused);
        if finished || paused {
            continue;
        }
        live += 1;
        if force_len > 0 {
            if drafts {
                fixed[i] += (e.cfg.base_width - 1).min(force_len as u32);
            }
            continue;
        }
        let copy = windows::copy_proposal(e, p.stream)?;
        if !copy.tokens.is_empty() {
            let rate = if e.cfg.own_copy_rates {
                // Safety: the plan's stream is live; copied_rate touches only
                // its copy history.
                windows::copied_rate(e, unsafe { &mut *p.stream }, copy.recalled)
            } else {
                e.cfg.copy_rate
            };
            owned[i] = allocate::chain_probabilities(&[rate], copy.tokens.len());
            continue;
        }
        if !drafts || !e.cfg.shared_heads {
            continue; // Model.shared_heads: no head drafts in a shared round
        }
        let cap = if e.backend.has_draft_capacity() {
            e.backend.draft_capacity(p.stream)
        } else {
            e.cfg.most_drafts
        };
        let shared = if e.cfg.shared_drafts > 0 {
            e.cfg.shared_drafts
        } else {
            e.cfg.most_drafts
        };
        let chain = if e.cfg.shared_mtp_cap > 0 {
            e.cfg.shared_mtp_cap
        } else {
            e.cfg.most_drafts
        };
        let limit = limits.as_ref().map_or(e.cfg.most_drafts, |l| l.depths[i]);
        let room = (draft_room - 1).max(0) as u32;
        let most = cap
            .min(shared)
            .min(chain)
            .min(e.cfg.most_drafts)
            .min(limit)
            .min(room);
        if most == 0 {
            continue;
        }
        neural[i] = true;
        // Safety: the stream's cached draft chances.
        let cached = unsafe { (*p.stream).draft_chances.clone() };
        let cut = unsafe { (*p.stream).draft_chances_cut };
        let known = cut.unwrap_or(cached.len()).min(cached.len()).min(most as usize);
        if known > 0 && (limits.is_none() || e.cfg.granted_depth) {
            let mut prices = vec![0.0; most as usize];
            prices[..known].copy_from_slice(&cached[..known]);
            // Safety: as above.
            let who = unsafe { windows::who(p.stream) };
            let rates = e.rule.rates(who)?.to_vec();
            let mut chance = cached[known - 1];
            for j in known..most as usize {
                chance *= rates[j.min(rates.len() - 1)];
                prices[j] = chance;
            }
            owned[i] = prices;
        } else {
            // Safety: as above.
            let who = unsafe { windows::who(p.stream) };
            let rates = e.rule.rates(who)?.to_vec();
            owned[i] = allocate::chain_probabilities(&rates, most as usize);
        }
    }
    if live == 0 {
        out.fill(0);
        return Ok(());
    }
    let probs: Vec<&[f64]> = owned.iter().map(Vec::as_slice).collect();
    let paired = e.rule.shared_price(live, sampled);
    let counts = if let Some(p) = paired {
        allocate::allocate_drafts(
            &fixed,
            &probs,
            &e.cfg.shared_costs,
            if e.rule.k.fixed_draft_block { p.plain } else { p.fixed },
            e.rule
                .row_cost
                .cap_rows(live, sampled, live.max(e.cfg.batch_rows as usize) as u64),
            allocate::HeadCost {
                plain_ms: Some(p.plain),
                block_ms: if e.rule.k.fixed_draft_block {
                    p.fixed + p.head - p.plain
                } else {
                    0.0
                },
                step_ms: if e.rule.k.fixed_draft_block {
                    0.0
                } else {
                    e.cfg.mtp_step_ms
                },
                extra_step_ms: if e.rule.k.fixed_draft_block {
                    0.0
                } else {
                    e.cfg.draft_step_ms
                },
                batched: e.cfg.draft_streams && allocate::priced_batched(),
                heads: Some(&neural),
                row_ms: p.row,
                least_rows: e.rule.row_cost.least_rows(live, sampled),
                ..allocate::HeadCost::default()
            },
        )
    } else {
        allocate::allocate_drafts(
            &fixed,
            &probs,
            &e.cfg.shared_costs,
            e.rule.overhead_ms(live, sampled),
            e.rule
                .row_cost
                .cap_rows(live, sampled, live.max(e.cfg.batch_rows as usize) as u64),
            allocate::HeadCost {
                row_ms: e.rule.row_cost.extra_ms(live, sampled),
                least_rows: e.rule.row_cost.least_rows(live, sampled),
                ..allocate::HeadCost::default()
            },
        )
    };
    for (&i, budget) in heads.iter().zip(out.iter_mut()) {
        *budget = if neural[i] { i64::from(counts[i]) } else { 0 };
    }
    if let Some(mut l) = limits {
        if e.cfg.granted_depth {
            pay_reserved(e, &mut l.who, &probs, heads, sampled, out)?;
        } else if !e.rule.k.hold_costs.is_empty() {
            pay_pass(e, &mut l.who, &probs, heads, sampled, out)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Cost, Model};
    use crate::fake::Fake;
    use crate::stream::{Spec, Stream};
    use crate::windows::Kind;
    use crate::FixedClock;

    fn costs(n: usize, ms: f64) -> Vec<Cost> {
        (1..=n)
            .map(|w| Cost {
                width: w as u32,
                ms,
            })
            .collect()
    }

    fn plan<'a>(s: &'a mut Stream<'static>) -> Plan<'a> {
        let stream: *mut Stream<'a> = unsafe {
            std::mem::transmute::<*mut Stream<'static>, *mut Stream<'a>>(
                s as *mut Stream<'static>,
            )
        };
        Plan {
            stream,
            position: 0,
            kind: Kind::None,
            held: 0,
            cost_probe_rows: None,
            probe_rows: None,
            tokens: &[],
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
    }

    /// Mirrors `shared_drafts.zig:126` test "shared draft prices: a short cached
    /// tree can grow when allocation returns more rows".
    #[test]
    fn a_short_cached_tree_can_grow_when_allocation_returns_more_rows() {
        let costs = costs(32, 1.0);
        let cfg = Config::new(
            &Model {
                exact_width: 32,
                drafts: 15,
                window_costs: &costs,
                batch_rows: 32,
                ..Model::default()
            },
            32,
            15,
        )
        .unwrap();
        let mut fake = Fake::new();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut fake, &mut clock);
        let mut s = Box::new(Stream::init(Spec::new("growth", &[7, 13, 29], 64)));
        s.draft_chances.extend_from_slice(&[0.8, 0.5]);
        let p = plan(&mut s);
        let mut out = [0i64; 1];
        budgets(&mut e, &[p], &[0], &mut out).unwrap();
        assert_eq!(out[0], 15);
    }

    /// Mirrors `shared_drafts.zig:149` test "shared draft prices: shared_drafts
    /// caps each stream of a round with no shared prices".
    #[test]
    fn shared_drafts_caps_each_stream_with_no_shared_prices() {
        let mut got = [[0i64; 2]; 2];
        for (cap, out) in [0u32, 3].into_iter().zip(got.iter_mut()) {
            let cfg = Config::new(
                &Model {
                    exact_width: 32,
                    drafts: 15,
                    shared_drafts: cap,
                    batch_rows: 32,
                    ..Model::default()
                },
                32,
                15,
            )
            .unwrap();
            let mut fake = Fake::new();
            let mut clock = FixedClock::default();
            let mut e = Engine::init(&cfg, &mut fake, &mut clock);
            let mut one = Box::new(Stream::init(Spec::new("one", &[7, 13, 29], 64)));
            let mut two = Box::new(Stream::init(Spec::new("two", &[7, 13, 29], 64)));
            let p1 = plan(&mut one);
            let p2 = plan(&mut two);
            // disjoint streams, plans borrow them only for this call
            let p1 = unsafe { std::mem::transmute::<Plan<'_>, Plan<'static>>(p1) };
            let p2 = unsafe { std::mem::transmute::<Plan<'_>, Plan<'static>>(p2) };
            budgets(&mut e, &[p1, p2], &[0, 1], out).unwrap();
        }
        assert_eq!(got[0], [15, 15]);
        assert_eq!(got[1], [3, 3]);
    }

    /// Mirrors `shared_drafts.zig:178` test "shared draft prices: plain forced
    /// streams cost one row and paused streams release their rows".
    #[test]
    fn plain_forced_streams_cost_one_row_and_paused_release_their_rows() {
        let costs = costs(8, 1.0);
        let cfg = Config::new(
            &Model {
                exact_width: 8,
                drafts: 7,
                window_costs: &costs,
                batch_rows: 8,
                ..Model::default()
            },
            8,
            7,
        )
        .unwrap();
        let mut fake = Fake::new();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut fake, &mut clock);
        let mut head = Box::new(Stream::init(Spec::new("head", &[7, 13, 29], 64)));
        let mut plain = Box::new(Stream::init(Spec {
            drafts: false,
            ..Spec::new("plain", &[7, 13, 29], 64)
        }));
        head.draft_chances.extend(std::iter::repeat_n(1.0, 7));
        plain.force.extend(std::iter::repeat_n(11u32, 5));
        let mut p_head = plan(&mut head);
        p_head.kind = Kind::Forced; // upstream's plan literal has kind forced for the plain row
        let mut p_plain = plan(&mut plain);
        p_plain.kind = Kind::Forced;
        let p_head = unsafe { std::mem::transmute::<Plan<'_>, Plan<'static>>(p_head) };
        let p_plain = unsafe { std::mem::transmute::<Plan<'_>, Plan<'static>>(p_plain) };
        let mut out = [0i64; 1];
        budgets(&mut e, &[p_head, p_plain], &[0], &mut out).unwrap();
        assert_eq!(out[0], 6);
        // Safety: the test owns the stream and pauses it between calls.
        unsafe {
            (*p_plain.stream).paused = true;
        }
        budgets(&mut e, &[p_head, p_plain], &[0], &mut out).unwrap();
        assert_eq!(out[0], 7);
    }

    /// Mirrors `shared_drafts.zig:204` test "shared draft prices: a cut chance
    /// tail prices by the rule's rates, not as a measured zero".
    #[test]
    fn a_cut_chance_tail_prices_by_the_rules_rates_not_as_a_measured_zero() {
        let cfg = Config::new(
            &Model {
                exact_width: 32,
                drafts: 5,
                batch_rows: 11,
                ..Model::default()
            },
            32,
            5,
        )
        .unwrap();
        let mut fake = Fake::new();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut fake, &mut clock);
        let mut cut = Box::new(Stream::init(Spec::new("cut", &[7, 13, 29], 64)));
        let mut zero = Box::new(Stream::init(Spec::new("zero", &[7, 13, 29], 64)));
        let mut grown = Box::new(Stream::init(Spec::new("grown", &[7, 13, 29], 64)));
        cut.draft_chances.extend_from_slice(&[0.9, 0.4, 0.0, 0.0, 0.0]);
        cut.draft_chances_cut = Some(2);
        zero.draft_chances.extend_from_slice(&[0.9, 0.4, 0.0, 0.0, 0.0]);
        let who = unsafe { windows::who(&mut *grown) };
        let rates = e.rule.rates(who).unwrap().to_vec();
        let mut continuation = [0.9, 0.4, 0.0, 0.0, 0.0];
        for j in 2..5 {
            continuation[j] = continuation[j - 1] * rates[j.min(rates.len() - 1)];
        }
        grown.draft_chances.extend_from_slice(&continuation);
        let p_cut = plan(&mut cut);
        let p_grown = plan(&mut grown);
        let p_zero = plan(&mut zero);
        let p_cut = unsafe { std::mem::transmute::<Plan<'_>, Plan<'static>>(p_cut) };
        let p_grown = unsafe { std::mem::transmute::<Plan<'_>, Plan<'static>>(p_grown) };
        let p_zero = unsafe { std::mem::transmute::<Plan<'_>, Plan<'static>>(p_zero) };
        let mut out = [0i64; 3];
        budgets(&mut e, &[p_cut, p_grown, p_zero], &[0, 1, 2], &mut out).unwrap();
        assert!(out[0] > out[2]);
        assert_eq!(out[1], out[0]);
    }
}
