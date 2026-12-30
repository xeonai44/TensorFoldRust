//! Per-slot candidate-selector probabilities for Inkling 2 Mini DFlash 2
//! (matching `tf_ink2_df2_walk` softcap softmax).
//!
//! Port of `zig/src/families/inkling2/metal/dflash2_probs.zig` (107 lines);
//! the inline test (`:75`) is mirrored. Labelled adaptation: the `align(1)`
//! `[*] const u16` candidate callbacks become safe `&[u16]` slices (the host
//! reference reads BF16 bit patterns; no production `unsafe`).

/// Selector rank, matching `dflash2_weights.zig:21  pub const rank`.
const RANK: usize = 256;
/// Selector top-k, matching `dflash2_weights.zig:22  pub const top_k`.
const TOP_K: usize = 16;

/// Upstream: `dflash2_probs.zig:5  fn bf16ToF32`.
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Upstream: `dflash2_probs.zig:9  fn bf16Round` (NaN and infinities pass
/// through unchanged; finite values round ties to even).
fn bf16_round(x: f32) -> f32 {
    let u = x.to_bits();
    if (u & 0x7f80_0000) == 0x7f80_0000 {
        return x;
    }
    f32::from_bits(u.wrapping_add(0x7fff + ((u >> 16) & 1)) & 0xffff_0000)
}

/// Computes per-slot softmax probabilities over the top-k walk candidates
/// using the exact softcap walk score.
///
/// Upstream: `dflash2_probs.zig:16  pub fn computeSlotProbs`.
///
/// # Panics
/// When the caller passes `rank > RANK`, `top > TOP_K`, or slices shorter
/// than the `depth`/`rank`/`top`/`vocab` strides read.
#[allow(clippy::too_many_arguments)]
pub fn compute_slot_probs(
    tval: &[f32],
    tid: &[u32],
    hid: &[u16],
    pred_cb: &[u16],
    succ_cb: &[u16],
    seq: &[u32],
    depth: usize,
    rank: usize,
    top: usize,
    vocab: usize,
    softcap: f32,
    out: &mut [f32],
) {
    assert!(rank <= RANK && top <= TOP_K);
    let mut ah = [0f32; RANK];
    let mut scores = [0f64; TOP_K];
    for e in 0..depth {
        let prev = seq[e];
        let chosen = seq[1 + e];
        if prev as usize >= vocab || chosen as usize >= vocab {
            out[e] = 0.0;
            continue;
        }
        let prev_i = prev as usize;
        let a_row = &pred_cb[prev_i * rank..][..rank];
        let h_row = &hid[e * rank..][..rank];
        for (t, (&a, &h)) in a_row.iter().zip(h_row).enumerate() {
            ah[t] = bf16_round(bf16_to_f32(a) * bf16_to_f32(h));
        }
        let mut max_s: f64 = f64::NEG_INFINITY;
        let mut chosen_s: f64 = f64::NEG_INFINITY;
        for (c, slot) in scores.iter_mut().take(top).enumerate() {
            let cand = tid[e * top + c];
            if cand as usize >= vocab {
                *slot = f64::NEG_INFINITY;
                continue;
            }
            let cand_i = cand as usize;
            let b_row = &succ_cb[cand_i * rank..][..rank];
            let mut s: f32 = tval[e * top + c];
            for (&a, &b) in ah[..rank].iter().zip(b_row) {
                s += a * bf16_to_f32(b);
            }
            let mut sf: f64 = f64::from(s);
            if softcap > 0.0 {
                let cap = f64::from(softcap);
                sf = cap * (sf / cap).tanh();
            }
            if !sf.is_finite() {
                *slot = f64::NEG_INFINITY;
                continue;
            }
            *slot = sf;
            if sf > max_s {
                max_s = sf;
            }
            if cand == chosen && sf > chosen_s {
                chosen_s = sf;
            }
        }
        if !max_s.is_finite() || !chosen_s.is_finite() {
            out[e] = 0.0;
            continue;
        }
        let mut sum_exp: f64 = 0.0;
        for &sf in scores.iter().take(top) {
            if sf.is_finite() {
                sum_exp += (sf - max_s).exp();
            }
        }
        out[e] = if sum_exp > 0.0 {
            ((chosen_s - max_s).exp() / sum_exp).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16(x: f32) -> u16 {
        (bf16_round(x).to_bits() >> 16) as u16
    }

    /// Mirrors `dflash2_probs.zig:75  test "DFlash2 computeSlotProbs matches
    /// walk softcap softmax and guards invalid tokens"`.
    #[test]
    fn dflash2_compute_slot_probs_matches_walk_softcap_softmax_and_guards_invalid_tokens() {
        let rank = 4;
        let top = 3;
        let vocab = 4;
        let mut pred = vec![0u16; vocab * rank];
        let mut succ = vec![0u16; vocab * rank];
        let mut hid = vec![0u16; 2 * rank];
        for t in 0..rank {
            pred[rank + t] = f32_to_bf16(1.0);
            hid[t] = f32_to_bf16(0.5);
            succ[2 * rank + t] = f32_to_bf16(1.0);
            succ[3 * rank + t] = f32_to_bf16(0.0);
        }
        let tval = [1.0f32, 1.0, f32::NAN, 0.5, 0.5, 0.5];
        let tid = [2u32, 3, 0, 1, 99, 2];
        let seq = [1u32, 2, 1];
        let mut out = [-1.0f32, -1.0];
        compute_slot_probs(
            &tval, &tid, &hid, &pred, &succ, &seq, 2, rank, top, vocab, 30.0, &mut out,
        );
        let s2 = 30.0 * (3.0f64 / 30.0).tanh();
        let s3 = 30.0 * (1.0f64 / 30.0).tanh();
        let expect0 = (1.0 / (1.0 + (s3 - s2).exp())) as f32;
        assert!((expect0 - out[0]).abs() <= 1e-6);
        assert!((0.5f32 - out[1]).abs() <= 1e-6);
        let bad_seq = [99u32, 2];
        let mut bad_out = [-1.0f32];
        compute_slot_probs(
            &tval,
            &tid,
            &hid,
            &pred,
            &succ,
            &bad_seq,
            1,
            rank,
            top,
            vocab,
            30.0,
            &mut bad_out,
        );
        assert_eq!(0.0f32, bad_out[0]);
    }
}
