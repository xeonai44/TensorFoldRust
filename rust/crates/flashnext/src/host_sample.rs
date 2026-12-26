//! Historical bf16 host sampler; shared serving uses batch_sample.zig and the
//! GPU rule.
//!
//! Port of `zig/src/families/flashnext/host_sample.zig` (196 lines): the
//! one-pass top-k draw and the wide reference-order draw over bf16 rows, with
//! the reference delegate to `lanes::sampling_row`.

use tensorfold_lanes::sampling::{self, Sampling, SamplingError};
use tensorfold_lanes::sampling_row;

/// Positive-temperature sampling for a stream, or null for the GPU argmax.
///
/// Upstream: `host_sample.zig:6  pub fn active`.
#[must_use]
pub fn active(params: Option<Sampling>) -> Option<Sampling> {
    let p = params?;
    if p.temperature > 0.0 { Some(p) } else { None }
}

/// k at most this takes the one-pass path; a wider (or unlimited) top-k takes
/// [`wide`].
///
/// Upstream: `host_sample.zig:15  pub const MAX_K`.
pub const MAX_K: usize = 256;

/// A bf16 word's order as an unsigned key: larger floats give larger keys, -0
/// and +0 the same.
///
/// Upstream: `host_sample.zig:18  fn key`.
fn key(word: u16) -> u16 {
    let w = if word == 0x8000 { 0 } else { word };
    if w & 0x8000 != 0 { !w } else { w | 0x8000 }
}

fn value(word: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(word) << 16))
}

/// The refusals under the Qwen error names (upstream `host_sample.zig:27`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QwenError {
    NonfiniteQwenLogits,
    NoAllowedQwenToken,
    Sampling(SamplingError),
    SamplingRow(sampling_row::Error),
}

impl std::fmt::Display for QwenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QwenError::NonfiniteQwenLogits => f.write_str("NonfiniteQwenLogits"),
            QwenError::NoAllowedQwenToken => f.write_str("NoAllowedQwenToken"),
            QwenError::Sampling(e) => e.fmt(f),
            QwenError::SamplingRow(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for QwenError {}

/// The unmasked row draw the one-pass [`draw`] must equal: core's
/// (`lanes::sampling_row`) under the Qwen error names.
///
/// Upstream: `host_sample.zig:26  pub fn reference`.
///
/// # Errors
/// [`QwenError`] for a nonfinite row, an empty row, or a sampler refusal.
pub fn reference(logits: &[u16], p: Sampling, position: u64) -> Result<u32, QwenError> {
    sampling_row::draw(logits, Some(p), position, &[]).map_err(|e| match e {
        sampling_row::Error::NonfiniteLogits => QwenError::NonfiniteQwenLogits,
        sampling_row::Error::NoAllowedToken => QwenError::NoAllowedQwenToken,
        sampling_row::Error::Sampling(s) => QwenError::Sampling(s),
    })
}

/// Row `row` of a `[rows, vocab]` bf16 logits buffer whose bytes start at
/// `base`, decoded little-endian. (Upstream aliases the buffer's bytes; this
/// port owns the row so no alignment or aliasing assumption is needed.)
///
/// Upstream: `host_sample.zig:35  pub fn row`.
///
/// # Panics
/// When `base` does not hold `at * vocab` whole bf16 words.
#[must_use]
pub fn row(base: &[u8], vocab: usize, at: usize) -> Vec<u16> {
    let start = at * vocab * 2;
    base[start..start + vocab * 2]
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

/// The draw for `logits` with `p` keyed at `position` (`p.temperature` above
/// 0).
///
/// Upstream: `host_sample.zig:40  pub fn draw`.
///
/// # Errors
/// [`QwenError`] for a nonfinite row or a sampler refusal.
pub fn draw(logits: &[u16], p: Sampling, position: u64) -> Result<u32, QwenError> {
    let k: usize = p.top_k as usize;
    if k == 0 || k > MAX_K || k >= logits.len() {
        return wide(logits, p, position);
    }
    let mut keys = [0u16; MAX_K];
    let mut ids = [0u64; MAX_K];
    let mut filled: usize = 0;
    for (id, &word) in logits.iter().enumerate() {
        if word & 0x7f80 == 0x7f80 {
            return Err(QwenError::NonfiniteQwenLogits); // exponent all ones: inf or nan
        }
        let x = key(word);
        if filled == k && x <= keys[k - 1] {
            continue;
        }
        let mut at = filled.min(k - 1);
        while at > 0 && x > keys[at - 1] {
            keys[at] = keys[at - 1];
            ids[at] = ids[at - 1];
            at -= 1;
        }
        keys[at] = x;
        ids[at] = id as u64;
        filled = (filled + 1).min(k);
    }
    let values: Vec<f64> = ids[..filled].iter().map(|&id| value(logits[id as usize])).collect();
    sampling::choose(&values, &ids[..filled], position, p)
        .map(|id| id as u32)
        .map_err(QwenError::Sampling)
}

/// Wide top-k in reference order, with probability cuts and bounded-noise
/// skips before the keyed draw.
///
/// Upstream: `host_sample.zig:65  fn wide`.
fn wide(logits: &[u16], p: Sampling, position: u64) -> Result<u32, QwenError> {
    let mut starts = vec![0u32; 1 << 16];
    for &word in logits {
        if word & 0x7f80 == 0x7f80 {
            return Err(QwenError::NonfiniteQwenLogits); // exponent all ones: inf or nan
        }
        starts[0xffff - key(word) as usize] += 1; // larger keys first
    }
    let mut at: u32 = 0;
    for c in &mut starts {
        let n = *c;
        *c = at;
        at += n;
    }
    let mut order = vec![0u32; logits.len()];
    for (id, &word) in logits.iter().enumerate() {
        let b = 0xffff - key(word) as usize;
        order[starts[b] as usize] = id as u32;
        starts[b] += 1;
    }
    let t = p.temperature.max(1e-6);
    let k = 1.max(
        (if p.top_k != 0 {
            p.top_k as usize
        } else {
            logits.len()
        })
        .min(logits.len()),
    );
    let x0 = value(logits[order[0] as usize]) / t;
    let mut keep = k;
    if p.top_p > 0.0 && p.top_p < 1.0 {
        let probs: Vec<f64> = order[..k]
            .iter()
            .map(|&id| (value(logits[id as usize]) / t - x0).exp())
            .collect();
        let total = pairwise_sum(&probs);
        let mut cum: f64 = 0.0;
        let mut below: usize = 0;
        for q in &probs {
            // cum only grows: past top_p no later one counts
            cum += q / total;
            if cum < p.top_p {
                below += 1;
            } else {
                break;
            }
        }
        keep = keep.min(below + 1);
    }
    if p.min_p > 0.0 {
        let floor = x0 + p.min_log();
        let mut n: usize = 0;
        for &id in &order[..keep] {
            if value(logits[id as usize]) / t >= floor {
                n += 1;
            }
        }
        keep = n;
    }
    let mut best: usize = 0;
    let mut best_score = f64::NEG_INFINITY;
    for (j, &id) in order[..keep].iter().enumerate() {
        let id = id as usize;
        let x = value(logits[id]) / t;
        if j > 0 {
            let d = best_score - x;
            if d > 38.0 {
                // finite noise is at most -log(-log(1 - 2^-52)) = 36.04; a
                // uniform that rounds to 1 gives +inf
                if best_score == f64::INFINITY {
                    break; // the first +inf stands: a later one ties, never passes
                }
                if sampling::uniform(p.seed, position, id as u64) != 1.0 {
                    continue;
                }
            } else if d > 1.0 && beyond_reach(p.seed, position, id as u64, d) {
                continue;
            }
        }
        let score = x - (-sampling::uniform(p.seed, position, id as u64).ln()).ln();
        if j == 0 || score > best_score {
            best = j;
            best_score = score;
        }
    }
    Ok(order[best])
}

/// `exp(-j)` for the whole nats below a candidate's shortfall, for
/// [`beyond_reach`].
///
/// Upstream: `host_sample.zig:132  const below_e`.
fn below_e() -> &'static [f64; 38] {
    static ONCE: std::sync::OnceLock<[f64; 38]> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        let mut e = [0f64; 38];
        for (j, v) in e.iter_mut().enumerate() {
            *v = (-(j as f64)).exp();
        }
        e
    })
}

/// Whether the Gumbel noise stays below d - 1; a uniform value rounded to 1 is
/// never skipped.
///
/// Upstream: `host_sample.zig:139  fn beyondReach`.
fn beyond_reach(seed: u64, position: u64, id: u64, d: f64) -> bool {
    // Above 0.5 this subtraction is exact; below it the bound cannot hold.
    let one_minus_u = 1.0 - sampling::uniform(seed, position, id);
    // -log(-log u) <= -log(1-u); compare against the whole-nat bound below d - 1.
    let j = (d.floor() - 1.0) as usize;
    one_minus_u >= below_e()[j] * (1.0 + 1e-9)
}

/// numpy's float64 pairwise sum, mirroring `lanes::sampling`'s unexported
/// helper (the same branches and `-0.0` start).
fn pairwise_sum(a: &[f64]) -> f64 {
    if a.len() < 8 {
        let mut res: f64 = -0.0;
        for v in a {
            res += v;
        }
        return res;
    }
    if a.len() <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[0..8]);
        let mut i = 8;
        while i < a.len() - (a.len() % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < a.len() {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = a.len() / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[0..n2]) + pairwise_sum(&a[n2..])
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::test_rng::Rng;

    /// Mirrors host_sample.zig:147.
    #[test]
    fn the_one_pass_draw_equals_the_reference_on_random_rows_with_ties_signed_zeros_and_every_top_k() {
        let mut rng = Rng::new(7);
        let mut words = vec![0u16; 4096];
        for trial in 0..40 {
            for w in &mut words {
                let u = rng.float() * 2.0 - 1.0;
                let f: f32 = (u * if trial % 2 == 0 { 3.0 } else { 20.0 }) as f32; // narrow, then wide
                *w = (f.to_bits() >> 16) as u16;
            }
            for j in 0..64 {
                let at = rng.less_than(words.len() as u32) as usize;
                words[at] = words[j];
            }
            let at = rng.less_than(words.len() as u32) as usize;
            words[at] = 0x8000;
            let at = rng.less_than(words.len() as u32) as usize;
            words[at] = 0;
            for k in [0u32, 1, 2, 20, 64, 256, 300, 4096] {
                for t in [0.6f64, 1.0, 1.5, 4.0] {
                    for cut in [(0.95, 0.0), (1.0, 0.0), (0.5, 0.05), (1.0, 0.2)] {
                        let p = Sampling {
                            seed: (trial as u64) * 31 + k as u64,
                            temperature: t,
                            top_k: k,
                            top_p: cut.0,
                            min_p: cut.1,
                        };
                        let pos = (trial as u64) * 7 + k as u64;
                        assert_eq!(
                            reference(&words, p, pos).unwrap(),
                            draw(&words, p, pos).unwrap(),
                            "trial {trial} k {k} t {t} cut {cut:?}"
                        );
                    }
                }
            }
        }
    }

    /// Mirrors host_sample.zig:171.
    #[test]
    fn wide_draw_preserves_reference_when_uniform_rounds_to_one() {
        let mut words = [0u16; 300];
        words[0] = 0x4280; // 64.0; other logits are zero
        let p = Sampling {
            seed: 2870505676250484375,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        assert_eq!(
            1.0,
            sampling::uniform(p.seed, 0, 4)
        );
        let expected = reference(&words, p, 0).unwrap();
        assert_eq!(4u32, expected);
        assert_eq!(expected, draw(&words, p, 0).unwrap());
        // the same candidate within the pruning bound (shortfall under 38), and
        // behind a different leader
        words[0] = 0x41a0; // 20.0
        assert_eq!(
            reference(&words, p, 0).unwrap(),
            draw(&words, p, 0).unwrap()
        );
        words[0] = 0;
        words[2] = 0x4280;
        assert_eq!(
            reference(&words, p, 0).unwrap(),
            draw(&words, p, 0).unwrap()
        );
    }

    /// Mirrors host_sample.zig:188.
    #[test]
    fn the_reference_refuses_an_empty_or_nonfinite_row_under_the_qwen_error_names() {
        let mut words = [0x3f80u16; 300];
        let p = Sampling {
            seed: 7,
            temperature: 0.7,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        };
        assert_eq!(
            Err(QwenError::NoAllowedQwenToken),
            reference(&[], p, 0)
        );
        words[5] = 0xff80;
        assert_eq!(
            Err(QwenError::NonfiniteQwenLogits),
            reference(&words, p, 0)
        );
        assert_eq!(
            Err(QwenError::NonfiniteQwenLogits),
            reference(
                &words,
                Sampling {
                    seed: 7,
                    temperature: 0.0,
                    top_k: 20,
                    top_p: 0.95,
                    min_p: 0.0,
                },
                0
            )
        );
    }
}
