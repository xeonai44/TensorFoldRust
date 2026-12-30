//! Shared verification and draft scheduling, with bounded all-plain
//! calibration rounds.
//!
//! Port of `zig/src/core/lanes/shared_round.zig` (112 lines).

use crate::backend::{DraftRequest, Verified, Window};
use crate::depth::Who;
use crate::engine::{Engine, OpenReach};
use crate::events::{bits, f, Value};
use crate::outgrown;
use crate::price_log;
use crate::shared_price;
use crate::stream::Stream;
use crate::windows::{self, Plan};
use crate::Error;
use tensorfold_engine::LogprobRow;

/// A shared round's windows in one forward, each verified, committed and
/// drafted alone; its heads drafted by `ask`.
/// Upstream: `shared_round.zig:18  pub fn run`.
pub fn run<'a>(e: &mut Engine<'a>, entries: &[*mut Stream<'a>]) -> Result<(), Error> {
    if e.cfg.plain_guard {
        run_priced(e, entries, true)
    } else {
        run_priced(e, entries, false)
    }
}

/// Upstream: `shared_round.zig:23  fn runPriced`.
fn run_priced<'a>(
    e: &mut Engine<'a>,
    entries: &[*mut Stream<'a>],
    independent: bool,
) -> Result<(), Error> {
    let mut sampled_before = false;
    if independent {
        for &s in entries {
            // Safety: the stream pointer.
            sampled_before |= unsafe { (*s).sampling.is_some() };
        }
    }
    let measured = independent && e.rule.shared_price(entries.len(), sampled_before).is_some();
    if !measured {
        e.clock.start();
    }
    e.flush_late()?;
    // An unmeasured plain price retains the original clock boundary.
    if measured {
        e.clock.start();
    }
    let arena = e.arena();
    let mut plans: Vec<Plan<'a>> = Vec::with_capacity(entries.len());
    for &s in entries {
        plans.push(e.plan_one(s, None)?);
    }
    let sampled = windows::any_sampled(&plans);
    let calibration = independent && shared_price::calibrate(e, &plans);
    if calibration {
        for p in plans.iter_mut() {
            crate::window_cut::prefix(arena, p, 0);
        }
    } else {
        windows::allocate(e, &mut plans)?;
    }
    crate::grammar_parallel::constrain(e, &mut plans)?;
    let mut windows_out: Vec<Window<'static>> = Vec::with_capacity(plans.len());
    let mut verified: Vec<Verified<'static>> = Vec::with_capacity(plans.len());
    let mut total: u64 = 0;
    for p in &plans {
        let w = windows::build(e, p, false)?;
        let rows = w.rows();
        let sampled_out: &'static mut [u32] = arena.alloc_slice_fill_default(rows);
        let drafts: &'static mut [u32] = arena.alloc_slice_fill_default(rows - 1);
        // Safety: the plan's stream pointer.
        let rows_lp: &'static mut [LogprobRow] =
            if unsafe { (*p.stream).logprobs.is_some() } {
                arena.alloc_slice_fill_default(rows)
            } else {
                &mut []
            };
        total += rows as u64;
        windows_out.push(w);
        verified.push(Verified {
            sampled: sampled_out,
            drafts,
            rows: rows_lp,
        });
    }
    if !outgrown::shared(e, &mut plans, &mut windows_out, &mut verified, &mut total)? {
        return Ok(());
    }
    let mut outcomes: Vec<crate::engine::Outcome> = Vec::with_capacity(plans.len());
    let mut paths: Vec<&'static [u32]> = Vec::with_capacity(plans.len());
    for ((p, w), o) in plans
        .iter()
        .zip(windows_out.iter())
        .zip(verified)
    {
        let Verified {
            sampled: sampled_out,
            drafts,
            rows: rows_lp,
        } = o;
        let tokens = windows::tokens(
            e,
            w,
            &Verified {
                sampled: sampled_out,
                drafts,
                rows: rows_lp,
            },
        );
        let parents = windows::row_parents(e, w)?;
        let sampled_s: &'static [u32] = sampled_out;
        let rows_lp_s: &'static [LogprobRow] = rows_lp;
        let outcome = e.conclude(
            p.stream,
            p.kind,
            p.recalled,
            p.parents.is_some(),
            p.lanes.is_some(),
            p.position,
            p.forced,
            p.branch_from,
            p.context_copy,
            p.copy_trusted,
            p.tried,
            p.graft_recalled,
            p.lanes,
            sampled_s,
            rows_lp_s,
            tokens,
            parents,
            w.positions,
        )?;
        paths.push(outcome.path);
        outcomes.push(outcome);
        let rows = w.rows() as u32;
        // Safety: the stream pointer.
        unsafe {
            let x = &mut *p.stream;
            x.min_rows = if x.min_rows == 0 {
                rows
            } else {
                x.min_rows.min(rows)
            };
        }
    }
    let mut heads: Vec<usize> = Vec::new();
    for (i, p) in plans.iter().enumerate() {
        // Safety: the stream pointer.
        if e.cfg.family_mtp && unsafe { (*p.stream).drafts } {
            heads.push(i);
        }
    }
    let mut whos: Vec<Who> = Vec::with_capacity(heads.len());
    for &i in &heads {
        // Safety: the stream pointer.
        whos.push(unsafe { windows::who(plans[i].stream) });
    }
    let mut budgets = vec![0i64; heads.len()];
    if calibration {
        budgets.fill(0);
    } else if e.cfg.allocate_shared_drafts {
        crate::shared_drafts::budgets(e, &plans, &heads, &mut budgets)?;
    } else if independent {
        let probe = windows::probe(e);
        e.rule
            .budgets_for(&whos, probe, sampled, &mut budgets, plans.len())?;
    } else {
        let probe = windows::probe(e);
        e.rule.budgets(&whos, probe, sampled, &mut budgets)?;
    }
    if e.log.is_some() {
        let ids: Vec<Value<'_>> = heads
            .iter()
            .map(|&i| Value::Str(unsafe { (*plans[i].stream).id }))
            .collect();
        crate::trail::event(
            e,
            &[
                f("ev", Value::Str("budgets")),
                f("streams", Value::List(arena.alloc_slice_copy(&ids))),
                f("depths", Value::I64s(arena.alloc_slice_copy(&budgets))),
            ],
        )?;
    }
    if !heads.is_empty() && e.cfg.draft_streams {
        // every stream's head in one batch (the backend drafts a depth for all
        // of them at once)
        let mut requests: Vec<DraftRequest<'_, 'a>> = Vec::with_capacity(heads.len());
        for (&h, &d) in heads.iter().zip(budgets.iter()) {
            let s = plans[h].stream;
            // Safety: the stream pointer.
            let cache_len = unsafe { (*s).cache_len };
            let mut r = DraftRequest::new(
                s,
                outcomes[h].follow,
                plans[h].position,
                cache_len + 1,
                d.max(0) as u32,
            );
            r.rows = Some(outcomes[h].path);
            requests.push(r);
        }
        e.ask_drafts(&mut requests)?;
    } else {
        for (&h, &d) in heads.iter().zip(budgets.iter()) {
            e.draft_late(
                plans[h].stream,
                plans[h].position,
                outcomes[h].follow,
                outcomes[h].path,
                Some(d),
            )?;
        }
    }
    if e.cfg.root_copies {
        for (&i, d) in heads.iter().zip(budgets.iter_mut()) {
            // Safety: the stream pointer.
            let next_count = unsafe { (*plans[i].stream).next.as_ref().map(|h| h.count) };
            if next_count == Some(0) {
                *d = 0;
            }
        }
    }
    e.backend.keep(&windows_out, &paths)?;
    if e.cfg.timed {
        // the drafts budgets priced past each stream's first are no part of the
        // round's overhead
        let mut steps: i64 = 0;
        for &d in &budgets {
            steps = if e.cfg.draft_streams && crate::allocate::priced_batched() {
                steps.max(d - 1)
            } else {
                steps + (d - 1).max(0)
            };
        }
        let ms = e.clock.elapsed_ms(crate::backend::Mark::Overhead)
            - e.cfg.draft_step_ms * steps as f64;
        crate::trail::event(
            e,
            &[
                f("ev", Value::Str("overhead")),
                f("streams", Value::Int(plans.len() as i64)),
                f("rows", Value::Int(total as i64)),
                f("ms", bits(ms)),
            ],
        )?;
        // the log covers both grant paths; only the plain guard's price observes
        // them
        let head_ms = e.rule.priced_head_ms(&budgets);
        if price_log::enabled(e)? {
            price_log::round(
                e,
                &plans,
                &windows_out,
                price_log::Round {
                    trial: calibration,
                    sampled,
                    ms,
                    head_ms,
                    heads: &heads,
                    depths: &budgets,
                },
            )?;
        }
        if independent {
            let mut plain = total == plans.len() as u64;
            for &d in &budgets {
                plain = plain && d == 0;
            }
            e.rule.observe_shared_price(
                plans.len() as u32,
                total,
                ms,
                sampled,
                head_ms,
                plain,
                calibration,
            );
        }
        let head_all = e.rule.head_ms(&budgets);
        e.rule
            .observe_overhead(plans.len() as u32, total, ms, sampled, head_all)?;
    }
    let _ = OpenReach::Rule;
    Ok(())
}
