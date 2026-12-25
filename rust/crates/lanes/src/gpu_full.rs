//! Host reference of tf_sample_full, the Metal engine's draw for rows
//! tf_gpu_sample would cut to 1,024 candidates.
//!
//! Port of `zig/src/core/lanes/gpu_full.zig` (147 lines): the full-vocabulary
//! predicate, the row's draw, the kept-token plan (nucleus extended by bits of
//! key then id), the kernel-ordered mass and the race.

use crate::gpu_rule::{self as rule, Cand};
use crate::gpu_select;
use tensorfold_engine::Sampling;

/// Tokens this far (in logits / T) below the row's max never win the race: its
/// noise spans under 19.5.
///
/// Upstream: `gpu_full.zig:8  pub const never`.
pub const NEVER: f32 = 24.0;

/// Candidates tf_gpu_sample keeps (re-exported for the callers that named the
/// predicate's bound before gpu_rule landed).
pub const CANDIDATES: u32 = rule::CANDIDATES as u32;

const BELOW_ONE: f32 = f32::from_bits(0x3F7F_FFFF);

/// A place in the (value desc, id asc) order.
///
/// Upstream: `gpu_full.zig:13  pub const Mark`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    pub key: u32,
    pub id: u32,
}

/// Past every token.
///
/// Upstream: `gpu_full.zig:16  pub const end`.
pub const END: Mark = Mark {
    key: 0,
    id: 0xFFFF_FFFF,
};

/// Before every token.
///
/// Upstream: `gpu_full.zig:19  const start`.
const START: Mark = Mark {
    key: 0xFFFF_FFFF,
    id: 0xFFFF_FFFF,
};

/// A row's kept tokens: those at or above `lo`, at or before `top` (top_k) and
/// at or before `cut` (top_p).
///
/// Upstream: `gpu_full.zig:22  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub inv_t: f32,
    pub m: f32,
    pub lo: f32,
    pub top: Mark,
    pub cut: Mark,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan {
            inv_t: 0.0,
            m: 0.0,
            lo: 0.0,
            top: END,
            cut: END,
        }
    }
}

/// Whether the Metal engine draws with tf_sample_full: top_k off, or above the
/// candidates tf_gpu_sample keeps.
///
/// Upstream: `gpu_full.zig:26  pub fn fullVocabulary`.
pub fn full_vocabulary(s: Sampling) -> bool {
    s.top_k == 0 || s.top_k > rule::CANDIDATES as u32
}

/// One row's draw as the Metal engine draws it: argmax, tf_gpu_sample for top_k
/// 1 to 1,024, else tf_sample_full.
///
/// Upstream: `gpu_full.zig:31  pub fn draw`.
pub fn draw(
    logits: &[f32],
    s: Option<Sampling>,
    position: u32,
    ids: Option<&[u32]>,
) -> u32 {
    if let Some(st) = s {
        if full_vocabulary(st) {
            return sample(logits, st, position, ids);
        }
    }
    rule::sample(logits, s, position, ids)
}

/// tf_sample_full's draw of one row: the plan, then the race at `position`.
///
/// Upstream: `gpu_full.zig:37  pub fn sample`.
pub fn sample(logits: &[f32], s: Sampling, position: u32, ids: Option<&[u32]>) -> u32 {
    race(logits, &plan(logits, s), s.seed, position, ids)
}

/// Keep tf_uniform below 1: its top value rounds to 1.0, a +inf score that would
/// win from anywhere in the vocabulary.
///
/// Upstream: `gpu_full.zig:42  pub fn raceUniform`.
pub fn race_uniform(seed: u64, position: u32, id: u32) -> f32 {
    rule::uniform24(seed, position, id).min(BELOW_ONE)
}

/// Upstream: `gpu_full.zig:46  fn atOrBefore`.
fn at_or_before(k: u32, i: u32, m: Mark) -> bool {
    k > m.key || (k == m.key && i <= m.id)
}

/// Upstream: `gpu_full.zig:50  fn after`.
fn after(k: u32, i: u32, m: Mark) -> bool {
    k < m.key || (k == m.key && i > m.id)
}

/// Upstream: `gpu_full.zig:54  fn beats`.
fn beats(s: f32, k: u32, i: u32, bs: f32, bk: u32, bi: u32) -> bool {
    s > bs || (s == bs && (k > bk || (k == bk && i < bi)))
}

/// Upstream: `gpu_full.zig:58  fn markOf`.
fn mark_of(c: Cand) -> Mark {
    Mark {
        key: rule::key(c.v),
        id: c.i,
    }
}

/// The kept set for `logits` under `s`, found as tf_sample_full finds it.
///
/// Upstream: `gpu_full.zig:62  pub fn plan`.
pub fn plan(logits: &[f32], s: Sampling) -> Plan {
    let r = rule::rule(s);
    let inv_t = r.inv_t;
    let mut m = f32::NEG_INFINITY;
    for &l in logits {
        m = m.max(l * inv_t);
    }
    let min_log = r.min_log;
    let mut p = Plan {
        inv_t,
        m,
        lo: (m + min_log).max(m - NEVER),
        top: END,
        cut: END,
    };
    let top_p = r.top_p;
    let mut kept = [Cand::default(); rule::CANDIDATES];
    let use_head = top_p > 0.0 && top_p < 1.0;
    let head: &mut [Cand] = if use_head {
        gpu_select::top(
            logits,
            inv_t,
            logits.len().min(rule::CANDIDATES),
            &mut kept,
        )
    } else {
        &mut []
    };
    if s.top_k != 0 && (s.top_k as usize) < logits.len() {
        if s.top_k as usize <= head.len() {
            p.top = mark_of(head[s.top_k as usize - 1]);
        } else {
            let mut order: Vec<Cand> = logits
                .iter()
                .enumerate()
                .map(|(i, &l)| Cand {
                    v: l * inv_t,
                    i: i as u32,
                })
                .collect();
            p.top = mark_of(gpu_select::nth(&mut order, s.top_k as usize - 1));
        }
    }
    if use_head {
        p.cut = nucleus(logits, &p, head, top_p);
    }
    p
}

/// The nucleus's last token: tf_gpu_sample's sequential sum over `head`, the
/// order's first 1,024, extended past them.
///
/// Upstream: `gpu_full.zig:84  pub fn nucleus`.
pub fn nucleus(logits: &[f32], p: &Plan, head: &[Cand], top_p: f32) -> Mark {
    let norm = mass(
        logits,
        p,
        1.0,
        f32::NEG_INFINITY,
        START,
        p.top,
        END,
        false,
    );
    let n = head.len().min(rule::CANDIDATES);
    let mut cum: f32 = 0.0;
    for c in &head[..n] {
        cum += (c.v - p.m).exp() / norm;
        if cum >= top_p {
            return mark_of(*c);
        }
    }
    extend(logits, p, norm, top_p, cum, mark_of(head[n - 1]))
}

/// The first place past `b` whose prefix reaches top_p, found by bits of key then
/// id; `END` when none can win.
///
/// Upstream: `gpu_full.zig:97  fn extend`.
fn extend(
    logits: &[f32],
    p: &Plan,
    norm: f32,
    top_p: f32,
    cum: f32,
    b: Mark,
) -> Mark {
    let prefix = cum + mass(logits, p, norm, p.lo, b, p.top, END, false);
    if prefix.partial_cmp(&top_p).is_none_or(|o| o.is_lt()) {
        return END;
    }
    let mut key: u32 = 0;
    let mut bit: u32 = 32;
    while bit > 0 {
        bit -= 1;
        let cand = key | (1u32 << bit);
        if cum
            + mass(
                logits,
                p,
                norm,
                p.lo,
                b,
                p.top,
                Mark {
                    key: cand,
                    id: 0xFFFF_FFFF,
                },
                false,
            )
            >= top_p
        {
            key = cand;
        }
    }
    let mut id: u32 = 0;
    let top_bit = 32 - ((logits.len() - 1) as u32).leading_zeros();
    bit = top_bit;
    while bit > 0 {
        bit -= 1;
        let cand = id | (1u32 << bit);
        if cand >= logits.len() as u32 {
            continue;
        }
        if cum
            + mass(
                logits,
                p,
                norm,
                p.lo,
                b,
                p.top,
                Mark { key, id: cand },
                true,
            )
            < top_p
        {
            id = cand;
        }
    }
    Mark { key, id }
}

/// The kernel's mass(): exp(v - m) / norm over tokens >= `lo`, after `b`,
/// inside `top` and `cut`, in its order.
///
/// Upstream: `gpu_full.zig:125  fn mass`.
#[allow(clippy::too_many_arguments)] // upstream gpu_full.zig:125's mass takes these seven bounds
fn mass(
    logits: &[f32],
    p: &Plan,
    norm: f32,
    lo: f32,
    b: Mark,
    top: Mark,
    cut: Mark,
    strict: bool,
) -> f32 {
    let mut lanes = [0.0f32; 1024];
    for (i, &l) in logits.iter().enumerate() {
        let v = l * p.inv_t;
        if v.partial_cmp(&lo).is_none_or(|o| o.is_lt()) {
            continue;
        }
        let k = rule::key(v);
        let id = i as u32;
        let inside = if strict {
            k > cut.key || (k == cut.key && id < cut.id)
        } else {
            at_or_before(k, id, cut)
        };
        if after(k, id, b) && at_or_before(k, id, top) && inside {
            lanes[i % 1024] += (v - p.m).exp() / norm;
        }
    }
    rule::lanes_sum(&lanes)
}

/// The race over a plan's kept tokens (value - log(-log(u))), ties to the earlier
/// token in the order.
///
/// Upstream: `gpu_full.zig:142  pub fn race`.
pub fn race(
    logits: &[f32],
    p: &Plan,
    seed: u64,
    position: u32,
    ids: Option<&[u32]>,
) -> u32 {
    let mut bs = f32::NEG_INFINITY;
    let mut bk: u32 = 0;
    let mut bi: u32 = 0xFFFF_FFFF;
    for (i, &l) in logits.iter().enumerate() {
        let v = l * p.inv_t;
        if v.partial_cmp(&p.lo).is_none_or(|o| o.is_lt()) {
            continue;
        }
        let k = rule::key(v);
        let id = i as u32;
        if !at_or_before(k, id, p.top) || !at_or_before(k, id, p.cut) {
            continue;
        }
        let mapped = match ids {
            Some(map) => map[i],
            None => id,
        };
        let u = race_uniform(seed, position, mapped);
        let score = v - (-u.ln()).ln();
        if beats(score, k, id, bs, bk, bi) {
            bs = score;
            bk = k;
            bi = id;
        }
    }
    let pick = bi.min(logits.len() as u32 - 1);
    match ids {
        Some(map) => map[pick as usize],
        None => pick,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_rule::Cand as RuleCand;

    /// Mirrors `gpu_full.zig:24-27`'s predicate test (gpu_full.rs's earlier
    /// port-added test): top_k off, or past the 1,024 candidates.
    #[test]
    fn full_vocabulary_gates_by_top_k() {
        let mut s = Sampling::default();
        assert!(!full_vocabulary(s)); // the default's top_k 20
        s.top_k = 0;
        assert!(full_vocabulary(s)); // off: the whole vocabulary
        s.top_k = CANDIDATES;
        assert!(!full_vocabulary(s)); // exactly the kept candidates
        s.top_k = CANDIDATES + 1;
        assert!(full_vocabulary(s));
    }

    /// Draws at or past `from` in `n` positions, by the engine's rule or by
    /// tf_gpu_sample's alone.
    ///
    /// Mirrors `gpu_full_test.zig:16  fn tailDraws`.
    fn tail_draws(logits: &[f32], s: Sampling, from: u32, n: u32, engine: bool) -> u32 {
        let mut count: u32 = 0;
        for pos in 0..n {
            let id = if engine {
                draw(logits, Some(s), pos, None)
            } else {
                rule::sample(logits, Some(s), pos, None)
            };
            count += u32::from(id >= from);
        }
        count
    }

    /// A token's rank in the (value desc, id asc) order of `logits` / T.
    ///
    /// Mirrors `gpu_full_test.zig:29  fn rank`.
    fn rank(logits: &[f32], inv_t: f32, id: u32) -> usize {
        let v = logits[id as usize] * inv_t;
        let mut n: usize = 0;
        for (i, &l) in logits.iter().enumerate() {
            n += usize::from(l * inv_t > v || (l * inv_t == v && i < id as usize));
        }
        n
    }

    /// The nucleus's length in float64: the shortest prefix of the order whose
    /// probability reaches top_p.
    ///
    /// Mirrors `gpu_full_test.zig:39  fn nucleus64`.
    fn nucleus64(logits: &[f32], inv_t: f32, top_p: f64) -> usize {
        let mut order: Vec<Cand> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| Cand {
                v: l * inv_t,
                i: i as u32,
            })
            .collect();
        let mut m = f32::NEG_INFINITY;
        for c in &order {
            m = m.max(c.v);
        }
        order.sort_by(|a, b| {
            if rule::better(*a, *b) {
                std::cmp::Ordering::Less
            } else if rule::better(*b, *a) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        let mut z: f64 = 0.0;
        for c in &order {
            z += ((c.v - m) as f64).exp();
        }
        let mut cum: f64 = 0.0;
        for (i, c) in order.iter().enumerate() {
            cum += ((c.v - m) as f64).exp() / z;
            if cum >= top_p {
                return i + 1;
            }
        }
        order.len()
    }

    /// A row of `n` logits in [-3, 0] from a fixed generator, with ties every
    /// `levels` steps when `levels` is not 0.
    ///
    /// Mirrors `gpu_full_test.zig:63  fn spread`.
    fn spread(logits: &mut [f32], levels: u32) {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for l in logits.iter_mut() {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u: f32 = (x >> 40) as f32;
            let r = u / 16_777_216.0;
            *l = if levels == 0 {
                -3.0 * r
            } else {
                -3.0 * (r * levels as f32).floor() / levels as f32
            };
        }
    }

    /// Mirrors `gpu_full_test.zig:81` test "the Metal engine draws top_k off and
    /// above 1,024 with tf_sample_full, the rest as before".
    #[test]
    fn the_metal_engine_draws_top_k_off_and_above_1024_with_tf_sample_full_the_rest_as_before() {
        assert!(full_vocabulary(Sampling {
            seed: 1,
            top_k: 0,
            ..Sampling::default()
        }));
        assert!(full_vocabulary(Sampling {
            seed: 1,
            top_k: 1025,
            ..Sampling::default()
        }));
        assert!(!full_vocabulary(Sampling {
            seed: 1,
            top_k: 1,
            ..Sampling::default()
        }));
        assert!(!full_vocabulary(Sampling {
            seed: 1,
            top_k: 1024,
            ..Sampling::default()
        }));
        let mut logits = [0.0f32; 2048];
        spread(&mut logits, 0);
        let s = Sampling {
            seed: 2,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
        };
        for pos in 0..50u32 {
            assert_eq!(
                rule::sample(&logits, Some(s), pos, None),
                draw(&logits, Some(s), pos, None)
            );
        }
        assert_eq!(rule::argmax(&logits), draw(&logits, None, 0, None));
    }

    /// Mirrors `gpu_full_test.zig:95` test "with top_k off and top_p 1.0 the
    /// whole vocabulary is drawn, not tf_gpu_sample's 1,024".
    #[test]
    fn with_top_k_off_and_top_p_1_the_whole_vocabulary_is_drawn_not_tf_gpu_samples_1024() {
        let logits = [0.0f32; 2048];
        let s = Sampling {
            seed: 3,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        assert_eq!(0, tail_draws(&logits, s, 1024, 400, false));
        let tail = tail_draws(&logits, s, 1024, 400, true);
        assert!((150..=250).contains(&tail), "tail {tail}");
    }

    /// Mirrors `gpu_full_test.zig:104` test "a nucleus past 1,024 tokens ends
    /// where its mass reaches top_p".
    #[test]
    fn a_nucleus_past_1024_tokens_ends_where_its_mass_reaches_top_p() {
        let logits = [0.0f32; 4096];
        let s = Sampling {
            seed: 5,
            temperature: 1.0,
            top_k: 0,
            top_p: 0.5,
            min_p: 0.0,
        };
        let p = plan(&logits, s);
        assert_eq!(2047, p.cut.id);
        let mut past: u32 = 0;
        for pos in 0..400u32 {
            let id = race(&logits, &p, s.seed, pos, None);
            assert!(id <= 2047);
            past += u32::from(id >= 1024);
        }
        assert!((150..=250).contains(&past), "past {past}");
        assert_eq!(0, tail_draws(&logits, s, 1024, 100, false));
        let mut row = [0.0f32; 4096];
        for levels in [0u32, 7] {
            spread(&mut row, levels);
            let q = plan(
                &row,
                Sampling {
                    seed: 5,
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 0.9,
                    min_p: 0.0,
                },
            );
            let want = nucleus64(&row, 1.0, 0.9);
            let got = rank(&row, 1.0, q.cut.id) + 1;
            assert!(want > 1024 && got + 2 >= want && got <= want + 2, "want {want} got {got}");
        }
    }

    /// Mirrors `gpu_full_test.zig:126` test "top_k above 1,024 keeps its top_k
    /// tokens and cuts its nucleus over them".
    #[test]
    fn top_k_above_1024_keeps_its_top_k_tokens_and_cuts_its_nucleus_over_them() {
        let logits = [0.0f32; 4096];
        let mut s = Sampling {
            seed: 9,
            temperature: 1.0,
            top_k: 3000,
            top_p: 1.0,
            min_p: 0.0,
        };
        let p = plan(&logits, s);
        assert_eq!(2999, p.top.id);
        let mut past: u32 = 0;
        for pos in 0..300u32 {
            let id = race(&logits, &p, s.seed, pos, None);
            assert!(id < 3000);
            past += u32::from(id >= 1024);
        }
        assert!(past >= 150);
        s.top_p = 0.5;
        let q = plan(&logits, s);
        assert!((1498..=1500).contains(&q.cut.id), "cut {}", q.cut.id);
    }

    /// Mirrors `gpu_full_test.zig:143` test "min_p keeps every token within
    /// ln(min_p) of the max, past 1,024 too".
    #[test]
    fn min_p_keeps_every_token_within_ln_min_p_of_the_max_past_1024_too() {
        let mut logits = [-10.0f32; 4096];
        logits[..2000].fill(0.0);
        let s = Sampling {
            seed: 11,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.01,
        };
        let mut past: u32 = 0;
        for pos in 0..300u32 {
            let id = draw(&logits, Some(s), pos, None);
            assert!(id < 2000);
            past += u32::from(id >= 1024);
        }
        assert!(past >= 100);
    }

    /// Mirrors `gpu_full_test.zig:156` test "where tf_gpu_sample's 1,024 hold
    /// the kept tokens both rules draw the same token".
    #[test]
    fn where_tf_gpu_samples_1024_hold_the_kept_tokens_both_rules_draw_the_same_token() {
        let mut logits = [0.0f32; 4096];
        for (i, l) in logits.iter_mut().enumerate() {
            *l = -0.05 * i as f32;
        }
        for s in [
            Sampling {
                seed: 13,
                temperature: 0.7,
                top_k: 0,
                top_p: 0.9,
                min_p: 0.0,
            },
            Sampling {
                seed: 14,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.05,
            },
        ] {
            for pos in 0..200u32 {
                assert_eq!(
                    rule::sample(&logits, Some(s), pos, None),
                    sample(&logits, s, pos, None)
                );
            }
        }
        for (i, l) in logits.iter_mut().enumerate() {
            *l = -0.001 * i as f32;
        }
        let s = Sampling {
            seed: 15,
            temperature: 1.0,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
        };
        let p = plan(&logits, s);
        assert!(p.cut.id > 1024);
        for pos in 0..200u32 {
            let id = race(&logits, &p, s.seed, pos, None);
            if id < 1024 {
                assert_eq!(id, rule::sample(&logits, Some(s), pos, None));
            }
        }
    }

    /// Mirrors `gpu_full_test.zig:174` test "a uniform that rounds to 1.0 does
    /// not win the race from the tail".
    #[test]
    fn a_uniform_that_rounds_to_1_does_not_win_the_race_from_the_tail() {
        assert_eq!(1.0f32, rule::uniform24(7, 66903620, 1500));
        assert!(race_uniform(7, 66903620, 1500) < 1.0);
        let mut logits = [-40.0f32; 2048];
        logits[..1024].fill(0.0);
        logits[1500] = -20.0;
        let p = plan(
            &logits,
            Sampling {
                seed: 7,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            },
        );
        assert!(race(&logits, &p, 7, 66903620, None) < 1024);
    }

    // ---- gpu_top_test.zig: rule.topCands, rule.sample and full.plan against a
    // reference that sorts the whole row, bit for bit. ----

    /// The whole row scaled and sorted: the reference every selection must
    /// equal. Mirrors `gpu_top_test.zig:13  fn sortedRow`.
    fn sorted_row(logits: &[f32], inv_t: f32, max: &mut f32) -> Vec<Cand> {
        let mut order: Vec<Cand> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| Cand {
                v: l * inv_t,
                i: i as u32,
            })
            .collect();
        let mut m = f32::NEG_INFINITY;
        for c in &order {
            m = m.max(c.v);
        }
        order.sort_by(|a, b| {
            if rule::better(*a, *b) {
                std::cmp::Ordering::Less
            } else if rule::better(*b, *a) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        *max = m;
        order
    }

    /// The row's normalizer as threadSum summed it: the scaled candidates in
    /// row order. Mirrors `gpu_top_test.zig:27  fn lanesNorm`.
    fn lanes_norm(logits: &[f32], inv_t: f32, m: f32) -> f32 {
        let mut lanes = [0.0f32; 1024];
        for (i, &l) in logits.iter().enumerate() {
            lanes[i % 1024] += (l * inv_t - m).exp();
        }
        rule::lanes_sum(&lanes)
    }

    /// rule.sample over a full sort: the sum of every token's mass is taken in
    /// row order, the rest reads the sorted row. Mirrors
    /// `gpu_top_test.zig:35  fn fullSortSample`.
    fn full_sort_sample(logits: &[f32], st: Sampling, position: u32) -> u32 {
        let r = rule::rule(st);
        let mut m: f32 = 0.0;
        let all = sorted_row(logits, r.inv_t, &mut m);
        let cap: usize = if r.top_k == 0 || r.top_k as usize > rule::CANDIDATES {
            rule::CANDIDATES
        } else {
            r.top_k as usize
        };
        let n: usize = all.len().min(rule::CANDIDATES).min(cap);
        let mut norm = lanes_norm(logits, r.inv_t, m);
        if r.top_k != 0 {
            norm = 0.0;
            for c in &all[..n] {
                norm += (c.v - m).exp();
            }
        }
        let mut keep: usize = n;
        if r.top_p > 0.0 && r.top_p < 1.0 {
            let mut cum: f32 = 0.0;
            for (j, c) in all[..n].iter().enumerate() {
                cum += (c.v - m).exp() / norm;
                if cum >= r.top_p {
                    keep = j + 1;
                    break;
                }
            }
        }
        if r.min_log > f32::NEG_INFINITY {
            let mut j: usize = 0;
            while j < keep && all[j].v >= m + r.min_log {
                j += 1;
            }
            keep = j;
        }
        let mut best: usize = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (t, c) in all[..keep].iter().enumerate() {
            let score = c.v - (-rule::uniform24(st.seed, position, c.i).ln()).ln();
            if t == 0 || score > best_score {
                best = t;
                best_score = score;
            }
        }
        all[best].i
    }

    /// full.plan over a full sort. Mirrors `gpu_top_test.zig:68  fn fullSortPlan`.
    fn full_sort_plan(logits: &[f32], s: Sampling) -> Plan {
        let r = rule::rule(s);
        let mut m: f32 = 0.0;
        let order = sorted_row(logits, r.inv_t, &mut m);
        let mut p = Plan {
            inv_t: r.inv_t,
            m,
            lo: (m + r.min_log).max(m - NEVER),
            top: END,
            cut: END,
        };
        if s.top_k != 0 && (s.top_k as usize) < logits.len() {
            let c = order[s.top_k as usize - 1];
            p.top = Mark {
                key: rule::key(c.v),
                id: c.i,
            };
        }
        if r.top_p > 0.0 && r.top_p < 1.0 {
            p.cut = nucleus(logits, &p, &order, r.top_p);
        }
        p
    }

    const KINDS: usize = 12;

    /// A row of 12 kinds: Gaussian, tied, equal, signed zeros, -inf, +inf, NaN,
    /// extremes, ramps, all -inf, plateaus. Mirrors `gpu_top_test.zig:85  fn fill`.
    fn fill(row: &mut [f32], kind: usize, state: &mut u64) {
        let mut next = || {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *state
        };
        let n = row.len() as f32;
        for (i, x) in row.iter_mut().enumerate() {
            let a = (next() >> 40) as f32 / 16_777_216.0;
            let b = (next() >> 40) as f32 / 16_777_216.0;
            let g: f32 = (-2.0 * (1.0 - a).ln()).sqrt() * (std::f32::consts::TAU * b).cos() * 3.0;
            let at = i as f32;
            *x = match kind {
                0 => g,
                1 => g.round() * 0.5,
                2 => 1.25,
                3 => {
                    if i % 2 == 0 {
                        0.0
                    } else {
                        -0.0
                    }
                }
                4 => {
                    if next() % 3 == 0 {
                        f32::NEG_INFINITY
                    } else {
                        g
                    }
                }
                5 => {
                    if next() % 40 == 0 {
                        f32::INFINITY
                    } else {
                        g
                    }
                }
                6 => {
                    if next() % 30 == 0 {
                        if next() % 2 == 0 {
                            f32::from_bits(0x7fc0_0000)
                        } else {
                            f32::from_bits(0xffc0_0000)
                        }
                    } else {
                        g
                    }
                }
                7 => match next() % 5 {
                    0 => 1e30,
                    1 => -1e30,
                    2 => 1e-30,
                    3 => 1.0e-42,
                    _ => g,
                },
                8 => at / n * 20.0,
                9 => (n - at) / n * 20.0,
                10 => f32::NEG_INFINITY,
                _ => -(at / 7.0).floor() * 0.001,
            };
        }
    }

    fn bits_equal_plan(a: &Plan, b: &Plan) -> bool {
        a.inv_t.to_bits() == b.inv_t.to_bits()
            && a.m.to_bits() == b.m.to_bits()
            && a.lo.to_bits() == b.lo.to_bits()
            && a.top == b.top
            && a.cut == b.cut
    }

    /// Mirrors `gpu_top_test.zig:121` test "top leaves the full sort's prefix
    /// and maximum, bit for bit, on every kind of row".
    #[test]
    fn top_leaves_the_full_sorts_prefix_and_maximum_bit_for_bit_on_every_kind_of_row() {
        let mut state: u64 = 4337;
        let mut row = [0.0f32; 3000];
        for len in [1usize, 2, 5, 63, 1024, 1025, 3000] {
            for kind in 0..KINDS {
                for inv_t in [1.0f32 / 0.7, 1e6, 0.001] {
                    fill(&mut row[..len], kind, &mut state);
                    let mut m: f32 = 0.0;
                    let want = sorted_row(&row[..len], inv_t, &mut m);
                    for n in [1usize, 2, 20, 1000, 1024, len] {
                        if n > len {
                            continue;
                        }
                        let mut got = vec![Cand::default(); n];
                        let top_m = rule::top_cands(&row[..len], inv_t, &mut got);
                        assert_eq!(m.to_bits(), top_m.to_bits());
                        assert_eq!(
                            lanes_norm(&row[..len], inv_t, m).to_bits(),
                            rule::thread_sum(&row[..len], inv_t, top_m).to_bits()
                        );
                        for (g, w) in got.iter().zip(&want[..n]) {
                            assert_eq!(g.v.to_bits(), w.v.to_bits());
                            assert_eq!(g.i, w.i);
                        }
                    }
                }
            }
        }
    }

    /// Mirrors `gpu_top_test.zig:139` test "sample and plan draw as the full
    /// sort does, on adversarial rows and every sampling rule".
    #[test]
    fn sample_and_plan_draw_as_the_full_sort_does_on_adversarial_rows_and_every_sampling_rule() {
        let mut state: u64 = 1234;
        let mut row = [0.0f32; 3000];
        let temperatures = [0.7f64, 1.0, 1e-9, 1e3];
        let settings = [
            (20u32, 0.95f64, 0.0f64),
            (0, 1.0, 0.0),
            (0, 0.9, 0.0),
            (1, 1.0, 0.0),
            (1024, 0.9, 0.05),
            (1500, 0.95, 0.0),
            (3000, 0.5, 0.0),
            (50, 1.0, 0.02),
            (7, 0.0, 0.9),
        ];
        for len in [7usize, 1025, 3000] {
            for kind in 0..KINDS {
                fill(&mut row[..len], kind, &mut state);
                for &t in &temperatures {
                    for &(k, p, min) in &settings {
                        let s = Sampling {
                            seed: 99 + kind as u64,
                            temperature: t,
                            top_k: k,
                            top_p: p,
                            min_p: min,
                        };
                        let want_plan = full_sort_plan(&row[..len], s);
                        assert!(bits_equal_plan(&want_plan, &plan(&row[..len], s)));
                        for position in [0u32, 17, 66903620] {
                            if (k as usize) <= rule::CANDIDATES {
                                assert_eq!(
                                    full_sort_sample(&row[..len], s, position),
                                    rule::sample(&row[..len], Some(s), position, None)
                                );
                            }
                            assert_eq!(
                                race(&row[..len], &want_plan, s.seed, position, None),
                                sample(&row[..len], s, position, None)
                            );
                        }
                    }
                }
            }
        }
    }

    /// Mirrors `gpu_top_test.zig:161` test "a vocabulary-sized row draws as its
    /// full sort does".
    #[test]
    fn a_vocabulary_sized_row_draws_as_its_full_sort_does() {
        let mut state: u64 = 201058;
        let mut owned = vec![0.0f32; 201058];
        for kind in [0usize, 1, 8] {
            fill(&mut owned, kind, &mut state);
            for &(k, p, min) in &[
                (20u32, 0.95f64, 0.0f64),
                (0, 1.0, 0.0),
                (0, 0.9, 0.0),
                (1, 1.0, 0.0),
                (1024, 0.9, 0.05),
            ] {
                let s = Sampling {
                    seed: 7,
                    temperature: 0.7,
                    top_k: k,
                    top_p: p,
                    min_p: min,
                };
                let want = full_sort_plan(&owned, s);
                assert!(bits_equal_plan(&want, &plan(&owned, s)));
                if (k as usize) <= rule::CANDIDATES {
                    assert_eq!(
                        full_sort_sample(&owned, s, 3),
                        rule::sample(&owned, Some(s), 3, None)
                    );
                }
            }
        }
    }

    // ---- gpu_draw_test.zig: frozen pre-selection reference, planted control and
    // selection places. ----

    /// Main's rule.sample before selection: a full sort of the row, kept whole
    /// as the reference every draw must equal.
    ///
    /// Upstream: `gpu_draw_test.zig:15  fn refSample`.
    fn ref_sample(
        logits: &[f32],
        s: Option<Sampling>,
        position: u32,
        ids: Option<&[u32]>,
    ) -> u32 {
        let Some(st) = s else {
            let at = rule::argmax(logits);
            return match ids {
                Some(m) => m[at as usize],
                None => at,
            };
        };
        let r = rule::rule(st);
        let kc = r.top_k;
        let cap: usize = if kc == 0 || kc as usize > rule::CANDIDATES {
            rule::CANDIDATES
        } else {
            kc as usize
        };
        let mut all: Vec<Cand> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| Cand {
                v: l * r.inv_t,
                i: i as u32,
            })
            .collect();
        let mut m = f32::NEG_INFINITY;
        for c in &all {
            m = m.max(c.v);
        }
        let mut lanes = [0.0f32; 1024];
        for (i, c) in all.iter().enumerate() {
            lanes[i % 1024] += (c.v - m).exp();
        }
        let z = rule::lanes_sum(&lanes);
        sort_with(&mut all, rule::better);
        let n: usize = all.len().min(rule::CANDIDATES).min(cap);
        let mut norm = z;
        if kc != 0 {
            norm = 0.0;
            for c in &all[..n] {
                norm += (c.v - m).exp();
            }
        }
        let mut keep: usize = n;
        if r.top_p > 0.0 && r.top_p < 1.0 {
            let mut cum: f32 = 0.0;
            for (j, c) in all[..n].iter().enumerate() {
                cum += (c.v - m).exp() / norm;
                if cum >= r.top_p {
                    keep = j + 1;
                    break;
                }
            }
        }
        if r.min_log > f32::NEG_INFINITY {
            let floor = m + r.min_log;
            let mut j: usize = 0;
            while j < keep && all[j].v >= floor {
                j += 1;
            }
            keep = j;
        }
        let mut best: usize = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (k, c) in all[..keep].iter().enumerate() {
            let id = match ids {
                Some(map) => map[c.i as usize],
                None => c.i,
            };
            let score = c.v - (-rule::uniform24(st.seed, position, id).ln()).ln();
            if k == 0 || score > best_score {
                best = k;
                best_score = score;
            }
        }
        let pick = all[best].i;
        match ids {
            Some(map) => map[pick as usize],
            None => pick,
        }
    }

    fn sort_with(items: &mut [Cand], better: fn(Cand, Cand) -> bool) {
        items.sort_by(|a, b| {
            if better(*a, *b) {
                std::cmp::Ordering::Less
            } else if better(*b, *a) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
    }

    /// The planted control: ties broken toward the higher id, an order the full
    /// sort never takes. Mirrors `gpu_draw_test.zig:80  fn tiesHighFirst`.
    fn ties_high_first(x: Cand, y: Cand) -> bool {
        let kx = rule::key(x.v);
        let ky = rule::key(y.v);
        kx > ky || (kx == ky && x.i > y.i)
    }

    /// Mirrors `gpu_draw_test.zig:151` test "gpu draw: a missing top-p cut fails
    /// the frozen full-vocabulary comparison".
    #[test]
    fn a_missing_top_p_cut_fails_the_frozen_full_vocabulary_comparison() {
        let row = [0.0f32; 4];
        let s = Sampling {
            seed: 0,
            temperature: 1.0,
            top_k: 0,
            top_p: 0.5,
            min_p: 0.0,
        };
        let want = full_sort_plan(&row, s);
        assert_eq!(0x8000_0000, want.cut.key);
        assert_eq!(1, want.cut.id);
        let mut missing_cut = plan(&row, s);
        assert!(bits_equal_plan(&want, &missing_cut));
        missing_cut.cut = END;
        assert!(!bits_equal_plan(&want, &missing_cut));
        let plain = full_sort_sample(&row, s, 0);
        let broken = race(&row, &missing_cut, s.seed, 0, None);
        assert_eq!(0, plain);
        assert_eq!(3, broken);
    }

    /// Mirrors `gpu_draw_test.zig:166` test "gpu draw: top and nth equal the full
    /// sort's places, NaNs, infinities and signed zeros included".
    #[test]
    fn top_and_nth_equal_the_full_sorts_places_nans_infinities_and_signed_zeros_included() {
        let mut state: u64 = 7;
        let mut kept = [Cand::default(); rule::CANDIDATES];
        for kind in 0..5 {
            for len in [1usize, 5, 1024, 2049] {
                let mut row = vec![0.0f32; len];
                fill(&mut row, kind, &mut state);
                let mut order: Vec<Cand> = row
                    .iter()
                    .enumerate()
                    .map(|(i, &l)| Cand {
                        v: l * 1.5,
                        i: i as u32,
                    })
                    .collect();
                sort_with(&mut order, rule::better);
                let n = len.min(rule::CANDIDATES);
                let head = gpu_select::top(&row, 1.5, n, &mut kept);
                assert_eq!(&order[..n], &head[..n]);
                for k in [0usize, len / 3, len / 2, len - 1] {
                    let mut scratch = order.clone();
                    // deterministic Fisher-Yates
                    for i in (1..scratch.len()).rev() {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let j = ((state >> 33) as usize) % (i + 1);
                        scratch.swap(i, j);
                    }
                    let got = gpu_select::nth(&mut scratch, k);
                    assert_eq!(order[k], got);
                }
            }
        }
    }

    /// Port-added reduced walk over `gpu_draw_test.zig`'s grid: every row kind
    /// and edge setting on a small letter of lengths, with and without an id
    /// map, checking `rule::sample`, `draw` and `plan` against the frozen full
    /// sort; the planted tie control catches the reference. (Upstream's timing
    /// and full 1,023..3,001 sweep are not mirrored: the grid is too heavy for
    /// the host test gate.)
    #[test]
    fn gpu_draw_selection_matches_mains_full_sort_and_the_planted_control_is_caught() {
        let temps = [1e-7f64, 0.3, 1.0, 2.5];
        let ps = [0.0f64, 0.5, 0.95, 1.0];
        let mins = [0.0f64, 0.05, 0.6];
        let mut state: u64 = 0x3396;
        let mut differ = 0usize;
        let mut planted = 0usize;
        for kind in 0..5 {
            for (li, len) in [1usize, 17, 1025].into_iter().enumerate() {
                let mut row = vec![0.0f32; len];
                fill(&mut row, kind, &mut state);
                let map: Vec<u32> = (0..len).map(|i| ((i * 7919 + 13) % len) as u32).collect();
                let ks = [
                    0u32,
                    1,
                    2,
                    20,
                    1023,
                    1024,
                    1025,
                    (len.max(2) - 1) as u32,
                    len as u32,
                    (len + 5) as u32,
                    u32::MAX,
                ];
                let mut gi = 0usize;
                for &temp in &temps {
                    for &k in &ks {
                        for &p in &ps {
                            for &mp in &mins {
                                let s = Sampling {
                                    seed: state,
                                    temperature: temp,
                                    top_k: k,
                                    top_p: p,
                                    min_p: mp,
                                };
                                let position = (gi * 31 + li) as u32;
                                let ids = if gi % 3 == 0 {
                                    Some(map.as_slice())
                                } else {
                                    None
                                };
                                let want = ref_sample(&row, Some(s), position, ids);
                                let got = rule::sample(&row, Some(s), position, ids);
                                differ += usize::from(want != got);
                                let planted_got = ref_sample_planted(&row, s, position, ids);
                                planted += usize::from(want != planted_got);
                                let pw = full_sort_plan(&row, s);
                                let ref_draw = if full_vocabulary(s) {
                                    race(&row, &pw, s.seed, position, ids)
                                } else {
                                    want
                                };
                                if ref_draw != draw(&row, Some(s), position, ids) {
                                    differ += 1;
                                }
                                let pg = plan(&row, s);
                                if !bits_equal_plan(&pw, &pg) {
                                    differ += 1;
                                }
                                gi += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(0, differ);
        assert!(planted > 0);
    }

    /// The planted-control walk over the frozen `refSample` with the wrong tie
    /// order (upstream `gpu_draw_test.zig:139  mismatches(true)`).
    fn ref_sample_planted(
        logits: &[f32],
        s: Sampling,
        position: u32,
        ids: Option<&[u32]>,
    ) -> u32 {
        let r = rule::rule(s);
        let kc = r.top_k;
        let cap: usize = if kc == 0 || kc as usize > rule::CANDIDATES {
            rule::CANDIDATES
        } else {
            kc as usize
        };
        let mut all: Vec<Cand> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| Cand {
                v: l * r.inv_t,
                i: i as u32,
            })
            .collect();
        let mut m = f32::NEG_INFINITY;
        for c in &all {
            m = m.max(c.v);
        }
        let mut lanes = [0.0f32; 1024];
        for (i, c) in all.iter().enumerate() {
            lanes[i % 1024] += (c.v - m).exp();
        }
        let z = rule::lanes_sum(&lanes);
        sort_with(&mut all, ties_high_first);
        let n: usize = all.len().min(rule::CANDIDATES).min(cap);
        let mut norm = z;
        if kc != 0 {
            norm = 0.0;
            for c in &all[..n] {
                norm += (c.v - m).exp();
            }
        }
        let mut keep: usize = n;
        if r.top_p > 0.0 && r.top_p < 1.0 {
            let mut cum: f32 = 0.0;
            for (j, c) in all[..n].iter().enumerate() {
                cum += (c.v - m).exp() / norm;
                if cum >= r.top_p {
                    keep = j + 1;
                    break;
                }
            }
        }
        if r.min_log > f32::NEG_INFINITY {
            let floor = m + r.min_log;
            let mut j: usize = 0;
            while j < keep && all[j].v >= floor {
                j += 1;
            }
            keep = j;
        }
        let mut best: usize = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (k, c) in all[..keep].iter().enumerate() {
            let id = match ids {
                Some(map) => map[c.i as usize],
                None => c.i,
            };
            let score = c.v - (-rule::uniform24(s.seed, position, id).ln()).ln();
            if k == 0 || score > best_score {
                best = k;
                best_score = score;
            }
        }
        let pick = all[best].i;
        match ids {
            Some(map) => map[pick as usize],
            None => pick,
        }
    }

    /// Keep `RuleCand` used in the test module's type-level check (the alias
    /// proves gpu_rule's candidate shape is the shared one).
    #[test]
    fn candidate_alias_is_the_rules() {
        let c: RuleCand = Cand { v: 1.0, i: 2 };
        assert_eq!(c.i, 2);
    }
}
