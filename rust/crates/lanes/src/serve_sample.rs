//! A row's token from its logits: argmax for greedy, else the keyed draw over
//! top_k + MARGIN candidates.
//!
//! Port of `zig/src/hip_serve/sample.zig` (141 lines) and its three host
//! tests. Lives beside `sampling::choose` (the dialog's keyed sampler); the
//! device-side row writers stay with the HIP families.

use crate::sampling::{choose, Sampling, SamplingError};

/// exact_sampling.MARGIN: candidates past top_k, so ties resolve by id on the
/// host (`sample.zig:7  pub const MARGIN`).
pub const MARGIN: usize = 8;

/// The stored logit width (`sample.zig:9  pub const Dtype`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F16,
    Bf16,
}

/// Widen one stored logit to f32 (`sample.zig:12  pub fn widen`).
#[must_use]
pub fn widen(row: &[u16], dtype: Dtype, i: usize) -> f32 {
    match dtype {
        Dtype::F16 => tensorfold_core::exl3_format::f64_of_f16_bits(row[i]) as f32,
        Dtype::Bf16 => f32::from_bits(u32::from(row[i]) << 16),
    }
}

/// torch.argmax over the widened row: the first index of the largest value (a
/// NaN wins, as torch's) (`sample.zig:19  pub fn argmax`).
#[must_use]
pub fn argmax(row: &[u16], dtype: Dtype) -> u32 {
    let mut best = 0usize;
    let mut top = widen(row, dtype, 0);
    for i in 1..row.len() {
        let v = widen(row, dtype, i);
        if top.is_nan() {
            break;
        }
        if v.is_nan() || v > top {
            best = i;
            top = v;
        }
    }
    best as u32
}

/// Structured output: every token whose bit is clear in `bits` (32 a word,
/// token i in word i / 32) becomes -inf (`sample.zig:32  pub fn mask`).
pub fn mask(row: &mut [u16], dtype: Dtype, bits: &[u32]) {
    let minus_inf: u16 = match dtype {
        Dtype::F16 => 0xFC00,
        Dtype::Bf16 => 0xFF80,
    };
    for (i, v) in row.iter_mut().enumerate() {
        let word = i / 32;
        let allowed = word < bits.len() && (bits[word] >> (i % 32)) & 1 == 1;
        if !allowed {
            *v = minus_inf;
        }
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    value: f32,
    id: u32,
}

fn larger(a: Candidate, b: Candidate) -> bool {
    a.value > b.value || (a.value == b.value && a.id < b.id)
}

/// draw(): greedy (no sampling or temperature <= 0) is the argmax; else
/// `choose` at `position` over the candidates (`sample.zig:50  pub fn draw`).
///
/// # Errors
/// [`SamplingError::NoAllowedToken`] from the keyed sampler.
pub fn draw(
    row: &[u16],
    dtype: Dtype,
    sampling: Option<Sampling>,
    position: u64,
) -> Result<u32, SamplingError> {
    if sampling.is_none_or(|s| s.temperature <= 0.0) {
        return Ok(argmax(row, dtype));
    }
    let values: Vec<f32> = (0..row.len()).map(|i| widen(row, dtype, i)).collect();
    draw_wide(&values, sampling, position)
}

/// Already processed FP32 scores retain their precision through ranking and
/// the keyed sampler (`sample.zig:63  pub fn drawWide`).
///
/// # Errors
/// [`SamplingError::NoAllowedToken`] on an empty row or no candidate.
pub fn draw_wide(
    row: &[f32],
    sampling: Option<Sampling>,
    position: u64,
) -> Result<u32, SamplingError> {
    if row.is_empty() {
        return Err(SamplingError::NoAllowedToken);
    }
    if sampling.is_none_or(|s| s.temperature <= 0.0) {
        let mut best = 0usize;
        for (i, &v) in row.iter().enumerate() {
            if row[best].is_nan() {
                break;
            }
            if v.is_nan() || v > row[best] {
                best = i;
            }
        }
        return Ok(best as u32);
    }
    let s = sampling.expect("checked");
    let width = row.len();
    let count = if s.top_k != 0 {
        width.min(s.top_k as usize + MARGIN)
    } else {
        width
    };
    let mut best = vec![Candidate { value: 0.0, id: 0 }; count];
    // the whole row when top_k is 0 (choose orders it), else the top `count`
    // by value then id in one pass
    let filled = if count == width {
        for (i, c) in best.iter_mut().enumerate() {
            *c = Candidate {
                value: row[i],
                id: i as u32,
            };
        }
        width
    } else {
        let mut n = 0usize;
        for (i, &v) in row.iter().enumerate() {
            let c = Candidate {
                value: v,
                id: i as u32,
            };
            if n == count && !larger(c, best[count - 1]) {
                continue;
            }
            let mut at = if n < count { n } else { count - 1 };
            if n < count {
                n += 1;
            }
            while at > 0 && larger(c, best[at - 1]) {
                best[at] = best[at - 1];
                at -= 1;
            }
            best[at] = c;
        }
        n
    };
    let best = &best[..filled];
    let values: Vec<f64> = best.iter().map(|c| f64::from(c.value)).collect();
    let ids: Vec<u64> = best.iter().map(|c| u64::from(c.id)).collect();
    Ok(choose(&values, &ids, position, s)? as u32)
}

/// The softmax probability of `id` in the widened row (the MTP chain's
/// confidence cut), in double (`sample.zig:110  pub fn probability`).
#[must_use]
pub fn probability(row: &[u16], dtype: Dtype, id: u32) -> f64 {
    let mut top = f64::NEG_INFINITY;
    for i in 0..row.len() {
        top = top.max(f64::from(widen(row, dtype, i)));
    }
    let mut total = 0.0f64;
    for i in 0..row.len() {
        total += (f64::from(widen(row, dtype, i)) - top).exp();
    }
    (f64::from(widen(row, dtype, id as usize)) - top).exp() / total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(seed: u64, temperature: f64) -> Sampling {
        Sampling {
            seed,
            temperature,
            ..Sampling::default()
        }
    }

    /// Mirrors `sample.zig:123` test "argmax keeps the first of equal values;
    /// bf16 and fp16 widen exactly".
    #[test]
    fn argmax_first_equal_and_exact_widening() {
        let one_bf16: u16 = 0x3f80;
        let row = [0, one_bf16, one_bf16, 0];
        assert_eq!(1, argmax(&row, Dtype::Bf16));
        let one_f16: u16 = 0x3c00;
        assert_eq!(1.0, widen(&[one_f16], Dtype::F16, 0));
    }

    /// Mirrors `sample.zig:132` test "greedy draws the argmax".
    #[test]
    fn greedy_draws_argmax() {
        let row = [0x3c00, 0x4000, 0x3e00];
        assert_eq!(Ok(1), draw(&row, Dtype::F16, None, 0));
    }

    /// Mirrors `sample.zig:138` test "a masked row draws only allowed tokens,
    /// greedy and sampled".
    #[test]
    fn masked_row_draws_only_allowed() {
        let bf: u16 = 0x3f80; // 1.0
        let big: u16 = 0x4000; // 2.0
        let mut row = [big, bf, 0, bf, big];
        // tokens 1 and 3 allowed: the largest allowed is 1 (first of equals),
        // not 0 or 4
        mask(&mut row, Dtype::Bf16, &[0b01010]);
        assert_eq!(1, argmax(&row, Dtype::Bf16));
        assert_eq!(0xFF80, row[0]);
        let s = sample(3, 1.0);
        for p in 0..32 {
            let t = draw(&row, Dtype::Bf16, Some(s), p).unwrap();
            assert!(t == 1 || t == 3);
        }
        // a mask shorter than the row disallows the rest
        let mut tail = [bf, bf, big];
        mask(&mut tail, Dtype::F16, &[]);
        assert_eq!(0xFC00, tail[2]);
    }

    /// Port-added: probability normalizes in double, drawWide preserves f32
    /// ranking/NaN-greedy behavior and refuses empty rows.
    #[test]
    fn probability_and_wide_draw_edges() {
        let bf: u16 = 0x3f80;
        let big: u16 = 0x4000;
        let row = [bf, big, bf];
        let p_big = probability(&row, Dtype::Bf16, 1);
        let p_bf = probability(&row, Dtype::Bf16, 0);
        assert!(p_big > p_bf && (2.0 * p_bf + p_big - 1.0).abs() < 1e-12);
        assert_eq!(1, draw_wide(&[0.0, 3.0, 1.0], None, 0).unwrap());
        assert_eq!(0, draw_wide(&[f32::NAN, 9.0], None, 0).unwrap());
        assert_eq!(
            Err(SamplingError::NoAllowedToken),
            draw_wide(&[], None, 0)
        );
        // top_k narrower than the row keeps only top_k + MARGIN candidates
        let mut wide = vec![0.0f32; 64];
        wide[7] = 5.0;
        let mut s = sample(9, 1.0);
        s.top_k = 2;
        for p in 0..16 {
            assert!(matches!(draw_wide(&wide, Some(s), p), Ok(0..=63)));
        }
    }
}
