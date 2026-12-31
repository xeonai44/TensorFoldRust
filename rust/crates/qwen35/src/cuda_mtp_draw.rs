//! Coupled keyed-Gumbel and greedy draft draws for Qwen CUDA MTP: the host
//! rule/position/ranking helpers.
//!
//! Port of the host-pure half of `zig/src/families/qwen3_5/cuda_mtp_draw.zig`
//! (153 lines): `Spec` (`:14`), `ruleOf` (`:20`), `metaOf` (`:25`) and
//! `rankTreeRow` (`:94`). `launch` (`:30`) and `fetch` (`:69`) drive CUDA
//! buffers, staged copies, streams and kernels and stay device gaps.
//!
//! Labelled adaptations: `cuda.sample.Rule` is `lanes.gpu_rule.Rule` (the
//! same six fields; upstream's extern struct adds a zero `pad`), so
//! [`rule_of`] calls `gpu_rule::rule` exactly as `sample.ruleFor` calls
//! `s.gpuRule()`. `rankTreeRow`'s `w` is a plain host `&[u32]` (upstream's
//! `align(1)` words): reads past a short slice stop the row as a sentinel
//! does instead of trapping. `lanes.shape.ranks` and `lanes.draft_tree.lp_top`
//! are the ported `RANKS` 4 and `LP_TOP` 20.

use tensorfold_lanes::Sampling;
use tensorfold_lanes::draft_tree::LP_TOP as LANES_LP_TOP;
use tensorfold_lanes::gpu_full;
use tensorfold_lanes::gpu_rule::{self, Rule};
use tensorfold_lanes::shape::RANKS as LANES_RANKS;

/// Candidates a row's words hold (`draft_tree.zig:16  pub const lp_top`).
pub const LP_TOP: usize = LANES_LP_TOP;
/// Tree ranks a row returns (`shape.zig:6  pub const ranks`).
pub const RANKS: usize = LANES_RANKS;

/// One draft row's sampling rule and target verify position (1-based slot +
/// 1, matching `cuda_native.zig`'s verifyFn).
///
/// Upstream: `cuda_mtp_draw.zig:14  pub const Spec`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spec {
    pub sampling: Option<Sampling>,
    pub position: u64,
}

/// `sample.cu`'s Rule when `s` samples (temperature > 0), or `None` when `s`
/// decodes greedily.
///
/// Upstream: `cuda_mtp_draw.zig:20  pub fn ruleOf`.
#[must_use]
pub fn rule_of(s: Spec) -> Option<Rule> {
    s.sampling
        .filter(|sampling| sampling.temperature > 0.0)
        .map(gpu_rule::rule)
}

/// `sample.cu` keys row r at `static_cast<unsigned>(meta[r] + 1)`; wrapping
/// subtraction keeps every u64 position exact.
///
/// Upstream: `cuda_mtp_draw.zig:25  pub fn metaOf`.
#[must_use]
pub fn meta_of(position: u64) -> i32 {
    // @bitCast(@as(u32, @truncate(position -% 1)))
    position.wrapping_sub(1) as u32 as i32
}

/// Rank 0 is `picked`; runner-ups heuristically rank eligible `lp_top`
/// candidates, repeating `picked` if short.
///
/// Upstream: `cuda_mtp_draw.zig:94  pub fn rankTreeRow`.
#[must_use]
pub fn rank_tree_row(rl: Rule, position: u32, picked: u32, w: &[u32]) -> [u32; RANKS] {
    let mut out = [picked; RANKS];
    let mut v = [0.0_f32; LP_TOP];
    let mut n_valid: usize = 0;
    while n_valid < LP_TOP {
        let Some(&id) = w.get(2 + n_valid) else {
            break;
        };
        if id == 0xFFFF_FFFF {
            break;
        }
        let Some(&bits) = w.get(2 + LP_TOP + n_valid) else {
            break;
        };
        let logit = f32::from_bits(bits);
        if !logit.is_finite() {
            break;
        }
        v[n_valid] = logit * rl.inv_t;
        n_valid += 1;
    }
    if n_valid == 0 {
        return out;
    }
    let m = v[0];
    let mut keep: usize = if rl.top_k == 0 {
        n_valid
    } else {
        n_valid.min(rl.top_k as usize)
    };
    if rl.top_p > 0.0 && rl.top_p < 1.0 && keep > 0 {
        let denom_n: usize = if rl.top_k != 0 { keep } else { n_valid };
        let mut norm: f32 = 0.0;
        for &x in &v[..denom_n] {
            norm += (x - m).exp();
        }
        let mut cum: f32 = 0.0;
        for (j, &x) in v[..keep].iter().enumerate() {
            cum += (x - m).exp() / norm;
            if cum >= rl.top_p {
                keep = j + 1;
                break;
            }
        }
    }
    if rl.min_log > f32::NEG_INFINITY {
        let floor = m + rl.min_log;
        let mut j: usize = 0;
        while j < keep && v[j] >= floor {
            j += 1;
        }
        keep = j;
    }
    let full = rl.top_k == 0 || rl.top_k > gpu_rule::CANDIDATES as u32;
    let mut scores = [0.0_f32; LP_TOP];
    let mut keys = [0_u32; LP_TOP];
    let mut taken = [false; LP_TOP];
    for j in 0..n_valid {
        let id = w[2 + j];
        taken[j] = id == picked;
        let u = if full {
            gpu_full::race_uniform(rl.seed, position, id)
        } else {
            gpu_rule::uniform24(rl.seed, position, id)
        };
        scores[j] = v[j] - (-u.ln()).ln();
        keys[j] = gpu_rule::key(v[j]);
    }
    for slot in &mut out[1..] {
        let mut best: Option<usize> = None;
        for j in 0..keep {
            if taken[j] {
                continue;
            }
            if let Some(b) = best {
                let id_j = w[2 + j];
                let id_b = w[2 + b];
                if scores[j] > scores[b]
                    || (scores[j] == scores[b]
                        && (keys[j] > keys[b] || (keys[j] == keys[b] && id_j < id_b)))
                {
                    best = Some(j);
                }
            } else {
                best = Some(j);
            }
        }
        if let Some(b) = best {
            *slot = w[2 + b];
            taken[b] = true;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(seed: u64, top_k: u32, top_p: f64, min_p: f64) -> Rule {
        gpu_rule::rule(Sampling {
            seed,
            temperature: 1.0,
            top_k,
            top_p,
            min_p,
        })
    }

    /// Mirrors the `metaOf` wrapping assertions of `cuda_mtp_coupled_test.zig:66-69`.
    #[test]
    fn meta_of_wraps_every_position_to_the_u32_before_one() {
        for pos in [0_u64, 1, 65536, 0x1_0000_0000, 0x1_0000_0009] {
            let m = meta_of(pos);
            assert_eq!(pos as u32, (m as u32).wrapping_add(1));
        }
        assert_eq!(meta_of(0), -1);
        assert_eq!(meta_of(1), 0);
        assert_eq!(meta_of(0x1_0000_0001), 0);
        assert_eq!(meta_of(u64::MAX), -2);
    }

    /// Mirrors the `rankTreeRow` matrix of `cuda_mtp_coupled_test.zig:240-261`
    /// (the surrounding end-to-end draw/rig walk at `:175` is device-bound).
    #[test]
    fn rank_tree_row_anchors_rank_zero_and_orders_runner_up_branches() {
        let mut w_row: [u32; 43] = [0xFFFF_FFFF; 43];
        w_row[0] = 0;
        w_row[1] = 0;
        let flat_logits = [4.0_f32, 3.99, 3.98, 3.97, 3.96, 3.95, 0.5, 0.4];
        for (j, lv) in flat_logits.into_iter().enumerate() {
            w_row[2 + j] = 10 + j as u32;
            w_row[2 + 20 + j] = lv.to_bits();
        }
        let mut saw_reordered = false;
        for sd in 1_u64..32 {
            let r_full = rank_tree_row(rule(sd, 0, 0.95, 0.0), 9, 10, &w_row);
            if r_full[1] != 11 || r_full[2] != 12 {
                saw_reordered = true;
            }
            let r_cap = rank_tree_row(rule(sd, 2, 0.95, 0.0), 9, 10, &w_row);
            assert_eq!(r_cap[1], 11);
            assert_eq!(r_cap[2], 10);
            assert_eq!(r_cap[3], 10);
            let r_single = rank_tree_row(rule(sd, 1, 0.95, 0.0), 9, 10, &w_row);
            assert_eq!(r_single, [10; RANKS]);
            let r_topp = rank_tree_row(rule(sd, 0, 0.25, 0.0), 9, 10, &w_row);
            assert_eq!(r_topp[1], 11);
            assert_eq!(r_topp[2], 10);
            assert_eq!(r_topp[3], 10);
            let r_minp = rank_tree_row(rule(sd, 0, 0.95, 0.1), 9, 10, &w_row);
            assert!(r_minp[1] < 16 && r_minp[2] < 16 && r_minp[3] < 16);
        }
        assert!(saw_reordered);
    }

    /// Port-added: greedy detection, rule mapping and short/malformed rows.
    #[test]
    fn rule_of_and_short_rows_are_safe_host_defaults() {
        assert_eq!(rule_of(Spec::default()), None);
        let greedy = Spec {
            sampling: Some(Sampling {
                seed: 7,
                temperature: 0.0,
                ..Sampling::default()
            }),
            position: 3,
        };
        assert_eq!(rule_of(greedy), None);
        let sampled = Spec {
            sampling: Some(Sampling {
                seed: 7,
                temperature: 0.5,
                top_k: 3,
                top_p: 0.8,
                min_p: 0.05,
            }),
            position: 3,
        };
        let r = rule_of(sampled).expect("temperature > 0 samples");
        assert_eq!(r, gpu_rule::rule(sampled.sampling.expect("sampled")));
        assert_eq!(r.top_k, 3);
        assert!((r.inv_t - 2.0).abs() < 1e-6);
        // A short row or one with no valid candidate repeats `picked`.
        assert_eq!(rank_tree_row(r, 9, 42, &[]), [42; RANKS]);
        assert_eq!(rank_tree_row(r, 9, 42, &[0, 0, 0xFFFF_FFFF]), [42; RANKS]);
        let mut non_finite = [0_u32; 43];
        non_finite[2] = 11;
        non_finite[2 + 20] = f32::NAN.to_bits();
        assert_eq!(rank_tree_row(r, 9, 10, &non_finite), [10; RANKS]);
    }
}
