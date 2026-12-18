//! Shared rows by landing probability and forward costs between timed widths
//! (Python allocate.py, extend_costs).
//!
//! Port of `zig/src/core/lanes/allocate.zig`.

use crate::table::Table;

/// Upstream: `allocate.zig:6  pub const Cost = struct { width, ms }`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost {
    pub width: u32,
    pub ms: f64,
}

/// Draft prefixes per stream with the most expected tokens a ms; fixed rows always
/// run.
///
/// Upstream: `allocate.zig:9  pub fn allocate`. Returns the counts, one a
/// stream.
pub fn allocate(
    fixed: &[u32],
    probs: &[&[f64]],
    costs: &Table,
    overhead_ms: f64,
    max_rows: u64,
) -> Vec<u32> {
    allocate_drafts(
        fixed,
        probs,
        costs,
        overhead_ms,
        max_rows,
        HeadCost::default(),
    )
}

/// The most rows a round should take, by expected tokens a ms, with the head's
/// cost model.
///
/// Upstream: `allocate.zig:38  pub fn allocateDrafts`.
pub fn allocate_drafts(
    fixed: &[u32],
    probs: &[&[f64]],
    costs: &Table,
    overhead_ms: f64,
    max_rows: u64,
    head: HeadCost<'_>,
) -> Vec<u32> {
    let mut counts = vec![0u32; probs.len()];
    let mut best_counts = vec![0u32; probs.len()];
    let mut rows: u64 = fixed.iter().map(|&f| u64::from(f)).sum();
    let mut expected: f64 = rows as f64;
    let mut drafts: u64 = 0;
    let mut deepest: u32 = 0;
    let mut firsts: u64 = 0;
    let timed = !costs.is_empty();
    let mut live: u64 = 0;
    for f in fixed {
        live += u64::from(*f > 0);
    }
    let least = head.least_rows.min(max_rows);
    let mut best = if rows >= least {
        rate(
            costs,
            timed,
            rows,
            expected,
            head.plain_ms.unwrap_or(overhead_ms) + row_term(costs, timed, head, rows, live),
        )
    } else {
        f64::NEG_INFINITY
    };
    while rows < max_rows {
        // the likeliest next node, ties to the lowest stream (Python's
        // heapq of (-p, stream))
        let mut pick: Option<usize> = None;
        let mut pick_p: f64 = 0.0;
        for (s, p) in probs.iter().enumerate() {
            if counts[s] as usize >= p.len() {
                continue;
            }
            let v = p[counts[s] as usize];
            if pick.is_none() || v > pick_p {
                pick = Some(s);
                pick_p = v;
            }
        }
        let Some(s) = pick else { break };
        counts[s] += 1;
        let neural = match head.heads {
            Some(mask) => mask[s],
            None => true,
        };
        firsts += u64::from(neural && counts[s] == 1);
        rows += 1;
        drafts += u64::from(neural);
        if neural {
            deepest = deepest.max(counts[s]);
        }
        expected += pick_p;
        let steps: f64 = if head.batched {
            deepest.saturating_sub(u32::from(head.free_first)) as f64
        } else {
            (drafts - if head.free_first { firsts } else { 0 }) as f64
        };
        let extra_steps: f64 = if head.batched {
            deepest.saturating_sub(1) as f64
        } else {
            (drafts - firsts) as f64
        };
        if rows < least {
            continue;
        }
        let block_ms = if drafts > 0 { head.block_ms } else { 0.0 };
        let now = rate(
            costs,
            timed,
            rows,
            expected,
            overhead_ms
                + block_ms
                + head.step_ms * steps
                + head.extra_step_ms * extra_steps
                + row_term(costs, timed, head, rows, live),
        );
        if now > best || (!timed && head.step_ms == 0.0) {
            best = now;
            best_counts.copy_from_slice(&counts);
        }
    }
    // a measuring round whose width is out of reach takes every node on offer
    if best == f64::NEG_INFINITY {
        best_counts.copy_from_slice(&counts);
    }
    best_counts
}

/// A round's tokens a ms: the expected tokens over the table's time and the
/// overhead, or -1 when no time is known.
///
/// Upstream: `allocate.zig:101  fn rate`.
fn rate(costs: &Table, timed: bool, total: u64, expected: f64, overhead_ms: f64) -> f64 {
    let mut cost: f64 = 1.0;
    if timed {
        let Some(ms) = costs.get(total as i64) else {
            return -1.0;
        };
        cost = ms;
    }
    if cost + overhead_ms <= 0.0 {
        return -1.0;
    }
    expected / (cost + overhead_ms)
}

/// A chain's nodes' chances from per-depth acceptance (the j-th lands if every
/// earlier one did).
///
/// Upstream: `allocate.zig:52  pub fn chainProbabilities`.
pub fn chain_probabilities(rates: &[f64], count: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(count);
    let mut reach: f64 = 1.0;
    for j in 0..count {
        reach *= if j < rates.len() {
            rates[j]
        } else {
            rates[rates.len() - 1]
        };
        out.push(reach);
    }
    out
}

/// Costs for 1..=rows: timed widths as measured, interpolated between them, the
/// widest's ms a row past it.
///
/// Upstream: `allocate.zig:63  pub fn extendCosts`.
pub fn extend_costs(costs: &[Cost], rows: u32) -> Table {
    let mut out = Table::new();
    if costs.is_empty() {
        return out;
    }
    let mut measured: Vec<Cost> = costs.to_vec();
    measured.sort_by_key(|c| c.width);
    let widest = measured[measured.len() - 1];
    for total in 1..=rows {
        let value = if let Some(ms) = find(&measured, total) {
            ms
        } else if total > widest.width {
            widest.ms * total as f64 / widest.width as f64
        } else {
            let above = measured.iter().copied().find(|c| c.width > total);
            let below = measured.iter().copied().rev().find(|c| c.width < total);
            match (above, below) {
                (Some(above), Some(b)) => {
                    let span = (above.width - b.width) as f64;
                    b.ms + (above.ms - b.ms) * (total - b.width) as f64 / span
                }
                (Some(above), None) => above.ms,
                _ => unreachable!("a total between 1 and the widest has a cost"),
            }
        };
        out.put(total as i64, value);
    }
    out
}

fn find(costs: &[Cost], width: u32) -> Option<f64> {
    costs.iter().find(|c| c.width == width).map(|c| c.ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors allocate.zig:108 "allocate takes the widest round when no cost is
    /// timed".
    #[test]
    fn allocate_takes_the_widest_when_no_cost_is_timed() {
        let empty = Table::new();
        let probs: [&[f64]; 2] = [&[0.9, 0.5], &[0.8]];
        let counts = allocate(&[1, 1], &probs, &empty, 0.0, 8);
        assert_eq!(counts, [2, 1]);
    }

    /// Mirrors allocate.zig:117 "extendCosts interpolates and extrapolates".
    #[test]
    fn extend_costs_interpolates_and_extrapolates() {
        let t = extend_costs(
            &[Cost { width: 4, ms: 8.0 }, Cost { width: 2, ms: 4.0 }],
            6,
        );
        assert_eq!(t.get(1), Some(4.0));
        assert_eq!(t.get(3), Some(6.0));
        assert_eq!(t.get(6), Some(12.0));
    }
}

/// What a head pass costs: a fixed block, a step a draft, an optional plain
/// residual, and what this machine charges a row past the streams' first.
///
/// Upstream: `allocate.zig:20  pub const HeadCost`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeadCost<'a> {
    /// One fixed pass if any neural head runs; copies alone do not pay it.
    pub block_ms: f64,
    pub step_ms: f64,
    /// Fixed residual for the zero-draft option, independently measured.
    pub plain_ms: Option<f64>,
    /// Extra work past the first head step.
    pub extra_step_ms: f64,
    /// Copied rows do not run a neural head.
    pub heads: Option<&'a [bool]>,
    pub batched: bool,
    pub free_first: bool,
    /// What each row past a stream's first costs past the table on this
    /// machine (below it: less).
    pub row_ms: f64,
    /// A measuring round reaches this many rows, the likeliest nodes first,
    /// whatever they cost.
    pub least_rows: u64,
}

/// `head.row_ms` for the rows past the streams' first; a fall below the table
/// stops at the streams' plain width.
///
/// Upstream: `allocate.zig:91  pub fn rowTerm`.
pub fn row_term(costs: &Table, timed: bool, head: HeadCost<'_>, rows: u64, live: u64) -> f64 {
    let term = head.row_ms * rows.saturating_sub(live) as f64;
    if term >= 0.0 || !timed {
        return term;
    }
    let Some(at) = costs.get(rows as i64) else {
        return term;
    };
    let Some(plain) = costs.get(live.max(1) as i64) else {
        return term;
    };
    term.max(plain - at)
}

/// Whether a batched head prices as one step: `FZ_PRICE_BATCHED`, default
/// true.
///
/// Upstream: `allocate.zig:7  pub fn pricedBatched`.
pub fn priced_batched() -> bool {
    match std::env::var_os("FZ_PRICE_BATCHED") {
        Some(v) => v.as_encoded_bytes().first() != Some(&b'0'),
        None => true,
    }
}
