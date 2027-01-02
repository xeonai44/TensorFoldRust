//! A logprob row from one row of the XPU's logits on the host: the
//! normalizer, the pick, the `count` best ids.
//!
//! Port of `zig/src/native/xpu_logrow.zig` (161 lines): `expLow`, `Best`,
//! `row`, `windowRows` and the three inline walks. The XPU runner hooks
//! (`Logged`, `Runner::rowLogits`) stay with the unported device host.

use tensorfold_lanes::LogprobRow;
use tensorfold_lanes::backend::{Verified, Window};

/// The most alternatives a row carries (upstream `logprob.zig:4 max_top`).
const MAX_TOP: usize = 20;
const LANE_WIDTH: usize = 8;

/// `e^x` for `x <= 0` (under -80: 0), 1.5e-7 relative per unit of `|x|` at
/// worst: `2^n` by exponent bits, `2^f` by Taylor.
///
/// Upstream: `xpu_logrow.zig:11  fn expLow`.
#[must_use]
pub fn exp_low(x: [f32; LANE_WIDTH]) -> [f32; LANE_WIDTH] {
    let low = -80.0f32;
    let mut out = [0f32; LANE_WIDTH];
    for (slot, value) in out.iter_mut().zip(x) {
        let t = value.max(low) * std::f32::consts::LOG2_E; // log2(e)
        let n = t.round();
        let f = (t - n) * std::f32::consts::LN_2; // ln(2)
        let mut p = 1.0f32 / 5040.0;
        for c in [
            1.0f32 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
            1.0,
        ] {
            p = p * f + c;
        }
        let biased = n as i32 + 127;
        let scale = f32::from_bits((biased as u32) << 23);
        *slot = if value < low { 0.0 } else { p * scale };
    }
    out
}

/// The best `top` logits so far, by logit descending, ties to the lower id
/// (ids arrive in increasing order).
///
/// Upstream: `xpu_logrow.zig:27  const Best`.
struct Best {
    raw: [f32; MAX_TOP],
    ids: [u32; MAX_TOP],
    filled: usize,
    bar: f32,
}

impl Best {
    fn new() -> Best {
        Best {
            raw: [0.0; MAX_TOP],
            ids: [0; MAX_TOP],
            filled: 0,
            bar: f32::NEG_INFINITY,
        }
    }

    /// Upstream: `xpu_logrow.zig:33  fn add`.
    fn add(&mut self, id: usize, x: f32) {
        if x.is_nan() || x <= self.bar {
            return;
        }
        let mut slot = self.filled.min(MAX_TOP - 1);
        while slot > 0 && x > self.raw[slot - 1] {
            self.raw[slot] = self.raw[slot - 1];
            self.ids[slot] = self.ids[slot - 1];
            slot -= 1;
        }
        self.raw[slot] = x;
        self.ids[slot] = id as u32;
        self.filled = (self.filled + 1).min(MAX_TOP);
        if self.filled == MAX_TOP {
            self.bar = self.raw[MAX_TOP - 1];
        }
    }
}

/// The row of `logits` for `pick`: f64 normalizer, best ids by logit, ties to
/// the lower id; NaN or +inf: NaN logprob.
///
/// Upstream: `xpu_logrow.zig:48  pub fn row`.
#[must_use]
pub fn row(logits: &[f32], pick: u32, count: u8) -> LogprobRow {
    let mut most = f32::NEG_INFINITY;
    let mut finite = true;
    for &x in logits {
        if x > most {
            most = x;
        }
        if x.is_nan() || x == f32::INFINITY {
            finite = false;
        }
    }
    let mut sum: f64 = 0.0;
    let mut block = [0f32; LANE_WIDTH];
    let mut best = Best::new();
    let mut at = 0usize;
    while at + LANE_WIDTH <= logits.len() {
        let mut v = [0f32; LANE_WIDTH];
        v.copy_from_slice(&logits[at..at + LANE_WIDTH]);
        let mut shifted = [0f32; LANE_WIDTH];
        for i in 0..LANE_WIDTH {
            shifted[i] = v[i] - most;
        }
        let e = exp_low(shifted);
        for i in 0..LANE_WIDTH {
            block[i] += e[i];
        }
        if at % 64 == 56 {
            sum += block.iter().map(|&x| f64::from(x)).sum::<f64>();
            block = [0f32; LANE_WIDTH];
        }
        cb_update_best(&mut best, logits, at, LANE_WIDTH);
        at += LANE_WIDTH;
    }
    sum += block.iter().map(|&x| f64::from(x)).sum::<f64>();
    for (id, &x) in logits[at..].iter().enumerate() {
        sum += (f64::from(x) - f64::from(most)).exp();
        best.add(at + id, x);
    }
    let lse: f32 = most + (sum.ln() as f32);
    let nan = f32::NAN;
    let pick_logit = logits.get(pick as usize).copied().unwrap_or(nan);
    let mut r = LogprobRow {
        token: pick,
        logprob: if finite { pick_logit - lse } else { nan },
        count: count.min(MAX_TOP as u8),
        ..LogprobRow::default()
    };
    r.ids[..best.filled].copy_from_slice(&best.ids[..best.filled]);
    for (i, &x) in best.raw[..best.filled].iter().enumerate() {
        r.logprobs[i] = x - lse;
    }
    r
}

fn cb_update_best(best: &mut Best, logits: &[f32], at: usize, width: usize) {
    // Upstream first tests whether any lane beats the current bar; the add
    // loop is the same operation with or without that guard.
    for (i, &x) in logits[at..at + width].iter().enumerate() {
        best.add(at + i, x);
    }
}

/// The raw distributions behind each token a window's verify drew.
///
/// Safe host adaptation of `xpu_logrow.zig:109  pub fn windowRows`: the
/// caller passes each window's `logprobs` setting beside the windows so this
/// helper never dereferences `Window::stream`'s raw pointer.
///
/// # Errors
/// The source's own row-logits error.
pub fn window_rows<S: RowLogits>(
    src: &mut S,
    windows: &[Window<'_>],
    logprobs: &[Option<u8>],
    out: &mut [Verified<'_>],
    widths: &[u32],
) -> Result<(), S::Error> {
    let mut next: u32 = 0;
    for ((w, o), width) in windows.iter().zip(out.iter_mut()).zip(widths.iter()) {
        if o.rows.len() == *width as usize {
            for (slot, &pick) in o.rows.iter_mut().zip(o.sampled.iter()) {
                let p = logprobs_for(logprobs, next);
                let v = src.row_logits(next)?;
                *slot = row(v, pick, p);
                next += 1;
            }
        } else {
            next += *width;
        }
        let _ = w;
    }
    Ok(())
}

fn logprobs_for(values: &[Option<u8>], index: u32) -> u8 {
    values.get(index as usize).copied().flatten().unwrap_or(0)
}

/// The logits source a window verify reads row by row (upstream's
/// `src.rowLogits`).
pub trait RowLogits {
    type Error;

    /// Row `n`'s vocabulary logits.
    ///
    /// # Errors
    /// The source's refusal.
    fn row_logits(&mut self, n: u32) -> Result<&[f32], Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `xpu_logrow.zig:91` "draft sources: XPU logprob row: the vector
    /// exponential stays near the library's".
    #[test]
    fn the_vector_exponential_stays_near_the_librarys() {
        let mut x = [0f32; LANE_WIDTH];
        let mut k = 0f32;
        while k > -90.0 {
            for (i, v) in x.iter_mut().enumerate() {
                *v = k - i as f32 * 0.0113;
            }
            let got = exp_low(x);
            for (a, g) in x.iter().zip(got) {
                let want = f64::from(*a).exp();
                if *a < -80.0 {
                    assert_eq!(0f32, g);
                } else {
                    assert!(
                        (g - want as f32).abs() <= 1.5e-7 * (1.0 - a) * want.abs() as f32 + 1e-12,
                        "a={a} got={g} want={want}"
                    );
                }
            }
            k -= 0.37;
        }
    }

    /// Mirrors `xpu_logrow.zig:132` "draft sources: XPU logprob row:
    /// normalizer, best ids in order, ties to the lower id, a pick outside
    /// them".
    #[test]
    fn row_normalizer_best_ids_ties_and_pick_outside_them() {
        let mut l = [0f32; 130];
        for (i, x) in l.iter_mut().enumerate() {
            *x = (i % 7) as f32;
        }
        let r = row(&l, 5, 3);
        let mut exact = 0f64;
        for x in l {
            exact += (f64::from(x) - 6.0).exp();
        }
        let lse = 6.0 + exact.ln();
        assert_eq!(3, r.count);
        assert_eq!(&[6u32, 13, 20], &r.ids[..3]);
        assert!((r.logprobs[0] - (6.0 - lse) as f32).abs() < 1e-5);
        assert!((r.logprob - (5.0 - lse) as f32).abs() < 1e-5);
        assert_eq!(5, r.token);
        let all = row(&l, 6, 200);
        assert_eq!(MAX_TOP as u8, all.count);
    }

    /// Mirrors `xpu_logrow.zig:148` "draft sources: XPU logprob row: a NaN or
    /// +inf logit anywhere gives a NaN logprob, -inf is fine".
    #[test]
    fn row_nonfinite_logit_gives_nan_logprob_and_minus_inf_is_fine() {
        let mut l = [0f32; 131];
        for (i, x) in l.iter_mut().enumerate() {
            *x = (i % 5) as f32;
        }
        assert!(!row(&l, 3, 2).logprob.is_nan());
        for at in [0usize, 17, 128, 130] {
            for bad in [f32::NAN, f32::INFINITY] {
                let mut m = l;
                m[at] = bad;
                assert!(row(&m, 3, 2).logprob.is_nan());
            }
        }
        l[40] = f32::NEG_INFINITY;
        assert!(!row(&l, 3, 2).logprob.is_nan());
    }

    /// Port-added: `window_rows` fills only rows of windows whose width
    /// matches, advances the source counter by every width, and uses the
    /// requested logprob counts (including skipping non-requesting windows).
    #[test]
    fn window_rows_skips_short_outputs_and_reads_requested_rows() {
        struct Src(Vec<Vec<f32>>);
        impl RowLogits for Src {
            type Error = ();
            fn row_logits(&mut self, n: u32) -> Result<&[f32], ()> {
                self.0.get(n as usize).map(Vec::as_slice).ok_or(())
            }
        }
        let mut src = Src(vec![
            vec![0.0, 1.0, 2.0],
            vec![2.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0],
        ]);
        let mut sampled0 = [1u32];
        let mut sampled1 = [0u32, 2];
        let mut rows0 = [LogprobRow::default(); 1];
        let mut rows1 = [LogprobRow::default(); 2];
        let windows = [
            Window {
                stream: std::ptr::null_mut(),
                pending: 0,
                held: 0,
                tokens: &[],
                parents: None,
                positions: &[],
                early: false,
                masks: &[],
            },
            Window {
                stream: std::ptr::null_mut(),
                pending: 0,
                held: 1,
                tokens: &[],
                parents: None,
                positions: &[],
                early: false,
                masks: &[],
            },
        ];
        let logprobs = [Some(2u8), Some(1u8)];
        let mut out = [
            Verified {
                sampled: &mut sampled0,
                drafts: &mut [],
                rows: &mut rows0,
            },
            Verified {
                sampled: &mut sampled1,
                drafts: &mut [],
                rows: &mut rows1,
            },
        ];
        window_rows(&mut src, &windows, &logprobs, &mut out, &[1, 2]).expect("rows");
        assert_eq!(rows0[0].token, 1);
        assert_eq!(rows0[0].count, 2);
        assert_eq!(rows1[0].token, 0);
        assert_eq!(rows1[0].count, 1);
        assert_eq!(rows1[1].token, 2);
    }
}
