//! Draws from score rows: a sampled draw reads `fn_row_topk`'s top_k
//! candidates (`TF_FLASHNEXT_GPU_TOPK`), not the row.
//!
//! Port of the host-pure half of `zig/src/families/flashnext/cuda_mtp_draw.zig`
//! (lines 1-45): `topk_max`, `on`, `usable`, `drawTopk` and `bestFirst`. The
//! device candidate uploads, masks and batched draws stay device-bound gaps.

use tensorfold_core::proposal_rows::{Dtype, Scores};
use tensorfold_lanes::sampling::Sampling;

use crate::cuda_mtp::{promote, MtpError};
use crate::cuda_prompt_wt::VOCAB;

/// A sampled draw with `top_k` up to this reads candidates; a wider one (or
/// `top_k` 0) downloads its whole row.
///
/// Upstream: `cuda_mtp_draw.zig:17  pub const topk_max`.
pub const TOPK_MAX: usize = 64;

/// On by default (the same draws); `TF_FLASHNEXT_GPU_TOPK=0` downloads whole
/// rows.
///
/// Upstream: `cuda_mtp_draw.zig:20  pub fn on`.
#[must_use]
pub fn on() -> bool {
    match std::env::var("TF_FLASHNEXT_GPU_TOPK") {
        Ok(v) => match v.as_str() {
            "0" | "false" | "no" | "off" => false,
            "1" | "true" | "yes" | "on" => true,
            _ => true,
        },
        Err(_) => true,
    }
}

/// Whether a draw under `s` can read `fn_row_topk`'s candidates instead of
/// its whole row.
///
/// Upstream: `cuda_mtp_draw.zig:26  pub fn usable`.
#[must_use]
pub fn usable(s: Sampling) -> bool {
    s.temperature > 0.0 && s.top_k > 0 && s.top_k as usize <= TOPK_MAX && on()
}

/// `drawRow` over a row's candidates (its `top_k` bf16 values and their
/// columns, any order): choose draws from these alone.
///
/// Upstream: `cuda_mtp_draw.zig:31  pub fn drawTopk`.
///
/// # Errors
/// [`MtpError::ProposalScoreShape`] for an empty, oversized or mismatched
/// candidate list; [`MtpError::ProposalNonfinite`] for a nonfinite value or
/// an out-of-range column; plus the sampler's refusals.
pub fn draw_topk(
    vals: &[u16],
    cols: &[i32],
    ids: Option<&[u32]>,
    position: u64,
    s: Sampling,
) -> Result<u32, MtpError> {
    if vals.is_empty() || vals.len() > TOPK_MAX || vals.len() != cols.len() {
        return Err(MtpError::ProposalScoreShape);
    }
    let logical: u32 = match ids {
        Some(m) => m.len() as u32,
        None => VOCAB as u32,
    };
    let view = Scores {
        dtype: Dtype::Bf16,
        vocab: VOCAB as u32,
        logical,
        stride: logical,
        ids,
    };
    let mut v = [0f64; TOPK_MAX];
    let mut keys = [0u64; TOPK_MAX];
    for i in 0..vals.len() {
        v[i] = f64::from(promote(vals[i]));
        let c = cols[i];
        if !v[i].is_finite() || c < 0 || c as u32 >= logical {
            return Err(MtpError::ProposalNonfinite);
        }
        keys[i] = u64::from(
            view.global(c as u32)
                .map_err(|_| MtpError::ProposalNonfinite)?,
        );
    }
    Ok(tensorfold_lanes::sampling::choose(
        &v[..vals.len()],
        &keys[..vals.len()],
        position,
        s,
    )? as u32)
}

/// Whether `draws` reduces the window's rows to their best first: no masks,
/// and greedy or an unusable sampling.
///
/// Upstream: `cuda_mtp_draw.zig:114  pub fn bestFirst`.
#[must_use]
pub fn best_first(sm: Option<Sampling>, masks: &[u32]) -> bool {
    masks.is_empty() && (!crate::cuda_mtp::is_sampled(sm) || sm.is_some_and(|s| !usable(s)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_mtp::{draw_pick, draw_row};

    fn sampled() -> Sampling {
        Sampling {
            seed: 7,
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            min_p: 0.0,
        }
    }

    /// Upstream: `cuda_mtp_nonfinite_more_test.zig:238  test "Flash Next nonfinite: candidate shape refuses empty mismatched and oversized rows"`.
    #[test]
    fn candidate_shape_refuses_empty_mismatched_and_oversized_rows() {
        let sm = sampled();
        assert_eq!(
            draw_topk(&[], &[], None, 1, sm),
            Err(MtpError::ProposalScoreShape)
        );
        assert_eq!(
            draw_topk(&[0x3f80], &[], None, 1, sm),
            Err(MtpError::ProposalScoreShape)
        );
        let vals = [0x3f80u16; TOPK_MAX + 1];
        let cols = [0i32; TOPK_MAX + 1];
        assert_eq!(
            draw_topk(&vals, &cols, None, 1, sm),
            Err(MtpError::ProposalScoreShape)
        );
    }

    /// Upstream: `cuda_mtp_nonfinite_test.zig:75  test "Flash Next nonfinite: top-k rejects NaNs infinities and invalid columns before mapping or sampling"`.
    #[test]
    fn topk_rejects_nans_infinities_and_invalid_columns_before_mapping_or_sampling() {
        let s = sampled();
        for bad in [0x7fc1u16, 0xffc1, 0x7f80, 0xff80] {
            assert_eq!(
                draw_topk(&[0x3f80, bad], &[0, 1], Some(&[0, 3]), 12, s),
                Err(MtpError::ProposalNonfinite)
            );
        }
        for col in [-1i32, 2, i32::MAX] {
            assert_eq!(
                draw_topk(&[0x3f80, 0], &[0, col], Some(&[0, 3]), 12, s),
                Err(MtpError::ProposalNonfinite)
            );
        }
        assert_eq!(
            draw_topk(&[0x3f80], &[VOCAB as i32], None, 12, s),
            Err(MtpError::ProposalNonfinite)
        );
        let row = [0x3f80u16, 0, 0xbf80];
        let ids = [0u32, 3, 7];
        for position in 0..20 {
            assert_eq!(
                draw_row(&row, Some(&ids), position, Some(s)).unwrap(),
                draw_topk(&row[..2], &[0, 1], Some(&ids), position, s).unwrap()
            );
        }
    }

    /// Mirrors the host-testable equivalence of `cuda_mtp_nonfinite_more_test.zig:170`
    /// (finite head sampled candidates and full rows match the original draw
    /// and probability), without the CUDA fixture.
    #[test]
    fn finite_candidates_and_full_rows_match_the_original_draw_and_probability() {
        let row = [0x3f80u16, 0, 0xbf80];
        let ids = [0u32, 1, 2];
        let lse = 2.0f32;
        for position in 0..20u64 {
            let sm2 = Sampling {
                seed: 743,
                temperature: 0.8,
                top_k: 2,
                top_p: 1.0,
                min_p: 0.0,
            };
            // top_k 2: the candidates are the row's two best entries
            let expected = draw_row(&row, Some(&ids), position + 1, Some(sm2)).unwrap();
            let picked = draw_topk(&row[..2], &[0, 1], Some(&ids), position + 1, sm2).unwrap();
            assert_eq!(expected, picked);
            // the probability read from the candidate path matches drawPick's
            let full = draw_pick(&row, &ids, lse, position + 1, Some(sm2)).unwrap();
            assert_eq!(full.token, picked);
            let col = ids.iter().position(|id| *id == picked).unwrap();
            let prob = (f64::from(promote(row[col])) - f64::from(lse)).exp();
            assert_eq!(full.prob, prob);
            // top_k 0 draws from the whole row; the candidate list of all
            // three entries gives the same draw
            let sm0 = Sampling { top_k: 0, ..sm2 };
            let expected0 = draw_row(&row, Some(&ids), position + 1, Some(sm0)).unwrap();
            let picked0 = draw_topk(&row, &[0, 1, 2], Some(&ids), position + 1, sm0).unwrap();
            assert_eq!(expected0, picked0);
        }
    }

    /// Mirrors the host mask contract of `cuda_mtp_nonfinite_more_test.zig:199`
    /// (masks preserve single-column and empty draws and ignore excluded NaNs
    /// and infinity).
    #[test]
    fn masks_preserve_single_column_and_empty_draws_and_ignore_excluded_values() {
        let mut original = [0u16; 64];
        original[17] = 0x3f80;
        original[5] = 0x7fc1; // excluded NaN
        original[7] = 0x7f80; // excluded +inf
        let mut masked = original;
        crate::cuda_mtp::mask_row(&mut masked, &[1 << 17]);
        assert_eq!(masked[17], 0x3f80);
        assert_eq!(masked[5], 0xFF80);
        assert_eq!(masked[7], 0xFF80);
        for sm in [
            None,
            Some(Sampling { seed: 19, temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0 }),
            Some(Sampling { seed: 19, temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0 }),
        ] {
            assert_eq!(draw_row(&masked, None, 1, sm).unwrap(), 17);
        }
        // an empty mask leaves no allowed token: every entry is -inf, and the
        // greedy draw picks the first column without touching NaNs
        let mut empty = original;
        crate::cuda_mtp::mask_row(&mut empty, &[]);
        assert!(empty.iter().all(|v| *v == 0xFF80));
        assert_eq!(draw_row(&empty, None, 1, None).unwrap(), 0);
        // excluding the column that held a NaN/infinity never produces it
        let mut excluded = original;
        crate::cuda_mtp::mask_row(&mut excluded, &[!((1u32 << 5) | (1u32 << 7))]);
        assert_eq!(excluded[17], 0x3f80);
        assert_eq!(draw_row(&excluded, None, 1, None).unwrap(), 17);
    }

    /// Port-added: `bestFirst` is masks-empty plus greedy/unusable sampling.
    #[test]
    fn best_first_is_masks_empty_and_greedy_or_unusable() {
        let greedy = None;
        let sampled_sm = Some(sampled());
        let wide = Some(Sampling { top_k: TOPK_MAX as u32 + 1, ..sampled() });
        assert!(best_first(greedy, &[]));
        assert!(!best_first(greedy, &[1]));
        // sampled top_k 2 names an env-independent usable cap unless TF_FLASHNEXT_GPU_TOPK=0
        if on() {
            assert!(!best_first(sampled_sm, &[]));
            assert!(!best_first(sampled_sm, &[1]));
        }
        assert!(best_first(wide, &[]));
    }
}
