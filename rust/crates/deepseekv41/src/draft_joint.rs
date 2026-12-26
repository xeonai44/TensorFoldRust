//! Shared-round helpers: CPython's compensated sum and the marginal-gain
//! scans the depth and lookup planners price with.
//!
//! Port of `zig/src/families/deepseek_v41/draft/joint.zig` (the pure host
//! half: `PySum`, `weights`, `gains`, `allocate`, `expand`, `objective` and
//! their two host tests).

use crate::draft_costs::Costs;

pub const EPS: f64 = 1e-12;
pub const FAIR: f64 = 0.5;
pub const HOST_MS: f64 = 3.0;
pub const TPR0: f64 = 2.0;

/// CPython's `sum()` of floats (3.12+): Neumaier's compensated sum, the
/// compensation added at the end.
///
/// Upstream: `joint.zig:13  pub const PySum`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PySum {
    pub sum: f64,
    pub c: f64,
}

impl PySum {
    /// Upstream: `joint.zig:17  add`.
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        self.c += if self.sum.abs() >= x.abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }

    /// Upstream: `joint.zig:24  total`.
    #[must_use]
    pub fn total(self) -> f64 {
        if self.c != 0.0 && self.c.is_finite() {
            self.sum + self.c
        } else {
            self.sum
        }
    }
}

/// Each slot's weight (mode 2): `(mean tpr / tpr_s) ^ alpha`, scaled so
/// `sum w_s tpr_s = sum tpr_s`. Writes `out`.
///
/// Upstream: `joint.zig:30  weights`.
pub fn weights(tpr: &[Option<f64>], alpha: f64, out: &mut [f64]) {
    if tpr.is_empty() || alpha <= 0.0 {
        out.fill(1.0);
        return;
    }
    let mut total = PySum::default();
    for x in tpr {
        total.add(x.unwrap_or(TPR0).max(EPS));
    }
    let mean = total.total() / tpr.len() as f64;
    let mut dot = PySum::default();
    for (x, w) in tpr.iter().zip(out.iter_mut()) {
        let t = x.unwrap_or(TPR0).max(EPS);
        *w = (mean / t).powf(alpha);
        dot.add(*w * t);
    }
    let z = total.total() / dot.total();
    for w in out.iter_mut() {
        *w *= z;
    }
}

/// Marginal expected tokens of drafts `least+1 .. top`: `q_1 ... q_{j+1}`
/// for `j = least .. top - 1`, into `out`.
///
/// Upstream: `joint.zig:50  gains`.
pub fn gains(qs: &[f64], least: usize, top: usize, out: &mut Vec<f64>) {
    let mut run = 1.0;
    for (j, &q) in qs.iter().enumerate().take(top) {
        run *= q;
        if j >= least {
            out.push(run);
        }
    }
}

/// One slot's confidences and bounds.
///
/// Upstream: `joint.zig:59  Slot`.
#[derive(Clone, Copy, Debug)]
pub struct Slot<'a> {
    pub qs: &'a [f64],
    pub least: usize,
    pub top: usize,
    pub weight: f64,
}

#[derive(Clone, Copy, Debug)]
struct Cand {
    neg: f64,
    slot: u32,
    pos: u32,
}

fn before(a: &Cand, b: &Cand) -> std::cmp::Ordering {
    a.neg
        .partial_cmp(&b.neg)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then(a.slot.cmp(&b.slot))
        .then(a.pos.cmp(&b.pos))
}

/// Each slot's `k` into `ks` and the objective `sum w E - rate C(R)` without
/// constants. `shared`: the round's other rows.
///
/// Upstream: `joint.zig:75  allocate`.
pub fn allocate(
    slots: &[Slot<'_>],
    shared: u64,
    costs: &Costs,
    rate: f64,
    max_rows: u64,
    ks: &mut [usize],
) -> f64 {
    let mut base: u64 = shared;
    for (s, k) in slots.iter().zip(ks.iter_mut()) {
        *k = s.least.min(s.top);
        base += 1 + *k as u64;
    }
    let mut cands = Vec::new();
    let mut g = Vec::new();
    for (i, (s, &lo)) in slots.iter().zip(ks.iter()).enumerate() {
        g.clear();
        gains(s.qs, lo, lo.max(s.top), &mut g);
        for (j, &x) in g.iter().enumerate() {
            cands.push(Cand {
                neg: -x * s.weight,
                slot: i as u32,
                pos: (lo + j) as u32,
            });
        }
    }
    cands.sort_by(before);
    let room = max_rows.saturating_sub(base) as usize;
    let mut best_m = 0usize;
    let mut best = -rate * costs.rows_ms(base as i64);
    let mut acc = 0.0;
    for (i, c) in cands.iter().enumerate().take(room.min(cands.len())) {
        acc += -c.neg;
        let v = acc - rate * costs.rows_ms((base + i as u64 + 1) as i64);
        if v > best + EPS {
            best_m = i + 1;
            best = v;
        }
    }
    for c in &cands[..best_m] {
        ks[c.slot as usize] += 1;
    }
    best
}

/// Expand an allocation only when expected tokens / full round ms improves
/// 1%; scans all row counts (nonconvex).
///
/// Upstream: `joint.zig:111  expand`.
pub fn expand(
    slots: &[Slot<'_>],
    shared: u64,
    costs: &Costs,
    fixed_ms: f64,
    max_rows: u64,
    priced_rows: Option<u64>,
    ks: &mut [usize],
) -> usize {
    let mut rows: u64 = shared;
    let mut tokens = 0.0;
    let mut cands = Vec::new();
    for (i, (s, &k)) in slots.iter().zip(ks.iter()).enumerate() {
        rows += 1 + k as u64;
        let mut survival = 1.0;
        tokens += 1.0;
        for (j, &q) in s.qs[..s.top].iter().enumerate() {
            survival *= q;
            if j < k {
                tokens += survival;
            } else {
                cands.push(Cand {
                    neg: -survival,
                    slot: i as u32,
                    pos: j as u32,
                });
            }
        }
    }
    if rows >= max_rows || cands.is_empty() {
        return 0;
    }
    cands.sort_by(before);
    let baseline = tokens / (costs.rows_ms(priced_rows.unwrap_or(rows) as i64) + fixed_ms);
    let mut best = baseline;
    let mut count = 0usize;
    let limit = cands.len().min((max_rows - rows) as usize);
    for (i, c) in cands[..limit].iter().enumerate() {
        tokens -= c.neg;
        let ratio = tokens
            / (costs.rows_ms(priced_rows.unwrap_or(rows + i as u64 + 1) as i64) + fixed_ms);
        if ratio > best + EPS {
            best = ratio;
            count = i + 1;
        }
    }
    if best < baseline * 1.01 {
        return 0;
    }
    for c in &cands[..count] {
        ks[c.slot as usize] += 1;
    }
    count
}

/// `allocate`'s objective of given depths (the brute-force check).
///
/// Upstream: `joint.zig:166  objective`.
pub fn objective(
    slots: &[Slot<'_>],
    ks: &[usize],
    shared: u64,
    costs: &Costs,
    rate: f64,
) -> f64 {
    let mut total = 0.0;
    let mut rows: u64 = shared;
    let mut g = Vec::new();
    for (s, &k) in slots.iter().zip(ks.iter()) {
        g.clear();
        gains(s.qs, s.least, k, &mut g);
        let sum: f64 = g.iter().sum();
        total += s.weight * sum;
        rows += 1 + k as u64;
    }
    total - rate * costs.rows_ms(rows as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn costs(verify: &[f64], draft: f64) -> Costs {
        Costs {
            verify: verify.to_vec(),
            draft,
            slot: 0.0,
        }
    }

    /// Mirrors `joint.zig:133  test "expansion maximizes full round throughput under every depth floor and row cap"`.
    #[test]
    fn expansion_maximizes_full_round_throughput_under_every_depth_floor_and_row_cap() {
        let verify = [20.0, 22.0, 27.0, 27.0, 28.0, 33.0, 33.0, 34.0, 36.0, 40.0, 41.0, 42.0];
        let c = costs(&verify, 4.0);
        let qs = [[0.95, 0.9, 0.85, 0.8, 0.75], [0.9, 0.8, 0.7, 0.6, 0.5]];
        let slots = [
            Slot { qs: &qs[0], least: 1, top: 5, weight: 1.0 },
            Slot { qs: &qs[1], least: 1, top: 5, weight: 1.0 },
        ];
        for a in 1..6usize {
            for b in 1..6usize {
                for cap in 4..13u64 {
                    let mut ks = [a, b];
                    let mut es = [[0.0f64; 6]; 2];
                    for (q, e) in qs.iter().zip(es.iter_mut()) {
                        e[0] = 1.0;
                        let mut survival = 1.0;
                        for (j, &v) in q.iter().enumerate() {
                            survival *= v;
                            e[j + 1] = e[j] + survival;
                        }
                    }
                    let baseline = (es[0][a] + es[1][b]) / (c.rows_ms((2 + a + b) as i64) + 8.0);
                    let mut best = baseline;
                    for x in a..6usize {
                        for y in b..6usize {
                            if (2 + x + y) as u64 > cap {
                                continue;
                            }
                            best = best.max(
                                (es[0][x] + es[1][y])
                                    / (c.rows_ms((2 + x + y) as i64) + 8.0),
                            );
                        }
                    }
                    let added = expand(&slots, 0, &c, 8.0, cap, None, &mut ks);
                    let got = (es[0][ks[0]] + es[1][ks[1]])
                        / (c.rows_ms((2 + ks[0] + ks[1]) as i64) + 8.0);
                    assert!(ks[0] >= a && ks[1] >= b);
                    if best < baseline * 1.01 {
                        assert_eq!(0, added);
                        assert_eq!(baseline, got);
                    } else {
                        assert!((best - got).abs() <= 1e-12, "{best} {got}");
                    }
                }
            }
        }
    }

    /// Mirrors `joint.zig:184  test "allocate equals brute force over every allocation"`.
    /// Deterministic SplitMix-style generator in place of Zig's `DefaultPrng`.
    #[test]
    fn allocate_equals_brute_force_over_every_allocation() {
        let verify: Vec<f64> = (0..64)
            .map(|r| {
                21.0 + 4.0 * r as f64
                    + if r >= 8 { 3.0 } else { 0.0 }
            })
            .collect();
        let costs_ = costs(&verify, 3.5);
        let mut seed = 7u64;
        let mut next = || {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..200 {
            let mut qbuf = [[0.0f64; 5]; 3];
            let mut slots = [Slot { qs: &[], least: 0, top: 1, weight: 1.0 }; 3];
            for (s, q) in slots.iter_mut().zip(qbuf.iter_mut()) {
                for x in q.iter_mut() {
                    *x = next();
                }
                s.qs = q;
                s.least = if next() < 0.5 { 0 } else { 1 };
                s.top = 1 + (next() * 5.0) as usize % 5;
                s.weight = 0.5 + next();
            }
            // cap top to the five-element buffer
            for s in slots.iter_mut() {
                s.top = s.top.min(5);
            }
            let rate = 0.02 + 0.08 * next();
            let shared = 1u64;
            let max_rows = 64u64;
            let mut ks = [0usize; 3];
            let got = allocate(&slots, shared, &costs_, rate, max_rows, &mut ks);
            // brute force every depth tuple
            let mut best = f64::NEG_INFINITY;
            for a in 0..=5usize {
                for b in 0..=5usize {
                    for c in 0..=5usize {
                        let k = [a, b, c];
                        if k.iter().zip(slots.iter()).any(|(&ki, s)| ki < s.least || ki > s.top) {
                            continue;
                        }
                        if shared + k.iter().map(|&x| 1 + x as u64).sum::<u64>() > max_rows {
                            continue;
                        }
                        let v = objective(&slots, &k, shared, &costs_, rate);
                        if v > best {
                            best = v;
                        }
                    }
                }
            }
            assert!((best - got).abs() <= 1e-9, "{best} {got}");
        }
    }
}
