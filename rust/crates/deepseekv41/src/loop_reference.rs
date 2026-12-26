//! Serial host arithmetic for the R5-A entry and projection deltas.
//!
//! Port of `zig/src/families/deepseek_v41/loop_reference.zig` (114 lines)
//! and its two host tests. `@setFloatMode(.strict)` is Rust's default f32
//! arithmetic; `@mulAdd(f32, ...)` is `f32::mul_add`.

use tensorfold_core::bf16_round;

use crate::loop_adapter::{Entry, Pair};

/// The module's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadLoopReferenceShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadLoopReferenceShape")
    }
}

impl std::error::Error for Error {}

fn rms(x: &[f32]) -> f32 {
    let mut sum: f32 = 0.0;
    for &v in x {
        sum += v * v;
    }
    (sum / x.len() as f32 + 1e-6).sqrt()
}

/// Ascending K, one FP32 fused multiply-add at each step, with a FP32
/// accumulator and no intermediate narrowing
/// (`loop_reference.zig:12  pub fn lowRank`).
///
/// # Errors
/// [`Error::BadLoopReferenceShape`] when the matrices and buffers disagree.
pub fn low_rank(
    x: &[f32],
    w: &Pair,
    mid: &mut [f32],
    out: &mut [f32],
) -> Result<(), Error> {
    if x.len() != w.a.rows || mid.len() != w.a.cols || mid.len() != w.b.rows || out.len() != w.b.cols
    {
        return Err(Error::BadLoopReferenceShape);
    }
    mid.fill(0.0);
    for (k, &v) in x.iter().enumerate() {
        let arow = w.a.row(k);
        for (j, sum) in mid.iter_mut().enumerate() {
            *sum = v.mul_add(arow[j], *sum);
        }
    }
    out.fill(0.0);
    for (k, &v) in mid.iter().enumerate() {
        let brow = w.b.row(k);
        for (j, sum) in out.iter_mut().enumerate() {
            *sum = v.mul_add(brow[j], *sum);
        }
    }
    Ok(())
}

/// The scratch planes of [`entry`] (`loop_reference.zig:30  pub const Work`).
pub struct Work<'a> {
    pub pair: &'a mut [f32],
    pub mid: &'a mut [f32],
    pub delta: &'a mut [f32],
}

/// Entry for one token and one mHC stream. The prior precedes the anchor in
/// A's input (`loop_reference.zig:33  pub fn entry`).
///
/// # Errors
/// [`Error::BadLoopReferenceShape`] when the stream, matrices or buffers do
/// not line up.
pub fn entry(
    anchor: &[u16],
    prior: &[u16],
    w: &Entry,
    stream: usize,
    work: Work<'_>,
    out: &mut [u16],
) -> Result<(), Error> {
    let d = anchor.len();
    if d == 0
        || prior.len() != d
        || out.len() != d
        || w.gm.cols != d
        || w.gs.cols != d
        || stream >= w.gm.rows
        || stream >= w.gs.rows
        || work.pair.len() != 2 * d
        || work.delta.len() != d
    {
        return Err(Error::BadLoopReferenceShape);
    }
    if w.zero {
        out.copy_from_slice(anchor);
        return Ok(());
    }
    let matched;
    {
        let (ns, na) = work.pair.split_at_mut(d);
        for i in 0..d {
            ns[i] = bf16_round::value(prior[i]);
            na[i] = bf16_round::value(anchor[i]);
        }
        let a_rms = rms(na);
        let s_rms = rms(ns);
        for v in na.iter_mut() {
            *v /= a_rms;
        }
        for v in ns.iter_mut() {
            *v /= s_rms;
        }
        matched = a_rms / rms(ns);
    }
    low_rank(work.pair, &w.factor, work.mid, work.delta)?;
    let pair: &[f32] = work.pair;
    let (ns, _) = pair.split_at(d);
    let delta: &[f32] = work.delta;
    let gs_row = w.gs.row(stream);
    let gm_row = w.gm.row(stream);
    for i in 0..d {
        let x = bf16_round::value(anchor[i]);
        let correction = gs_row[i].tanh() * (ns[i] * matched - x);
        out[i] = bf16_round::bits((x + correction) + gm_row[i] * delta[i]);
    }
    Ok(())
}

/// Trainer projection rounding on BF16 output sites
/// (`loop_reference.zig:65  pub fn deltaBf16`).
#[must_use]
pub fn delta_bf16(raw: f32, scale: f32) -> u16 {
    bf16_round::bits(raw * scale)
}

/// The reference's BF16 addition with a separate rounding of the adapter
/// projection (`loop_reference.zig:70  pub fn addBf16`).
#[must_use]
pub fn add_bf16(base: u16, delta: u16) -> u16 {
    bf16_round::bits(bf16_round::value(base) + bf16_round::value(delta))
}

/// Row-parallel sites with reduce_results sum their two narrowed delta partials
/// before the final BF16 addition (`loop_reference.zig:75  pub fn addReduced`).
#[must_use]
pub fn add_reduced(base: u16, rank0: u16, rank1: u16) -> u16 {
    add_bf16(base, add_bf16(rank0, rank1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loop_adapter::{Matrix, Pair};

    /// Mirrors `loop_reference.zig:78  test "inner products follow left-to-right
    /// FP32 and projection rounding stays separate"`.
    #[test]
    fn inner_products_follow_left_to_right_fp32_and_projection_rounding_stays_separate() {
        let w = Pair {
            a: Matrix {
                words: vec![16777216.0, 1.0, -16777216.0],
                rows: 3,
                cols: 1,
                stride: 1,
            },
            b: Matrix {
                words: vec![2.0],
                rows: 1,
                cols: 1,
                stride: 1,
            },
        };
        let mut mid = [0.0f32; 1];
        let mut out = [0.0f32; 1];
        low_rank(&[1.0, 1.0, 1.0], &w, &mut mid, &mut out).unwrap();
        assert_eq!(0.0, out[0]);
        assert_eq!(
            0x3f81,
            add_bf16(0x3f80, delta_bf16(2f32.powi(-8) + 2f32.powi(-14), 1.0))
        );
        assert_eq!(0x3f81, add_reduced(0x3f80, 0x3b80, 0x3b80));
    }

    /// Mirrors `loop_reference.zig:92  test "workspace entry keeps zero gates
    /// exact and concatenates prior before anchor"`.
    #[test]
    fn workspace_entry_keeps_zero_gates_exact_and_concatenates_prior_before_anchor() {
        let m = |words: Vec<f32>, rows, cols| Matrix {
            words,
            rows,
            cols,
            stride: cols,
        };
        let mut w = Entry {
            factor: Pair {
                a: m(vec![1.0, 0.0], 2, 1),
                b: m(vec![1.0], 1, 1),
            },
            gm: m(vec![1.0], 1, 1),
            gs: m(vec![0.0], 1, 1),
            zero: false,
        };
        let mut pair = [0.0f32; 2];
        let mut mid = [0.0f32; 1];
        let mut delta = [0.0f32; 1];
        let mut out = [0u16; 1];
        entry(
            &[0x3f80],
            &[0xbf80],
            &w,
            0,
            Work {
                pair: &mut pair,
                mid: &mut mid,
                delta: &mut delta,
            },
            &mut out,
        )
        .unwrap();
        assert!(bf16_round::value(out[0]).abs() < 1e-5);
        w.zero = true;
        entry(
            &[0x8000],
            &[0x7f80],
            &w,
            0,
            Work {
                pair: &mut pair,
                mid: &mut mid,
                delta: &mut delta,
            },
            &mut out,
        )
        .unwrap();
        assert_eq!(0x8000, out[0]);
    }
}
