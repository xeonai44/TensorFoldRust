//! The Qwen3 language model's host pieces: the audio splice over a pass, its
//! greedy pick and margin, and RoPE's host tables.
//!
//! Port of `zig/src/families/qwen3_asr/lm.zig` (208 lines). The weight loader
//! (`Weights.load`), device buffers (`Buffers.alloc`) and the per-layer forward
//! (`forward`, `forwardHeads`) need a backend and are not part of this slice.

use crate::config::Text;

/// Audio rows spliced into a pass: `n` rows of the model's width at `ptr`,
/// standing at positions [at, at + n).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Splice {
    pub ptr: u64,
    pub at: usize,
    pub n: usize,
}

impl Splice {
    /// The rows standing in a pass over positions [pos, pos + rows): row `src`
    /// on, `len` of them, from pass row `dst`.
    /// Upstream: `lm.zig:56  pub fn within`.
    #[must_use]
    pub fn within(self, pos: usize, rows: usize) -> Option<(usize, usize, usize)> {
        let lo = self.at.max(pos);
        let hi = (self.at + self.n).min(pos + rows);
        if lo < hi {
            Some((lo - self.at, lo - pos, hi - lo))
        } else {
            None
        }
    }
}

/// The first largest bf16 logit (torch.argmax's tie rule); a NaN logit wins,
/// as torch's max does.
/// Upstream: `lm.zig:152  pub fn argmax`.
#[must_use]
pub fn argmax(logits: &[u16]) -> u32 {
    let mut best: usize = 0;
    let mut top = f32::NEG_INFINITY;
    for (i, &bits) in logits.iter().enumerate() {
        let v = f32::from_bits(u32::from(bits) << 16);
        if v.is_nan() {
            return i as u32;
        }
        if v > top {
            top = v;
            best = i;
        }
    }
    best as u32
}

/// The pick's lead over the best other logit (a greedy difference is listed
/// with it).
/// Upstream: `lm.zig:167  pub fn margin`.
#[must_use]
pub fn margin(logits: &[u16], best: u32) -> f32 {
    let mut other = f32::NEG_INFINITY;
    for (i, &bits) in logits.iter().enumerate() {
        if i != best as usize {
            other = other.max(f32::from_bits(u32::from(bits) << 16));
        }
    }
    f32::from_bits(u32::from(logits[best as usize]) << 16) - other
}

fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// RoPE's cos and sin at positions [0, n) as transformers stores them: fp32
/// angles, the values cast to bf16.
/// Upstream: `lm.zig:176  pub fn ropeTables`.
pub fn rope_tables(t: Text, cs: &mut [f32], sn: &mut [f32], n: usize) {
    let dim = t.head_dim;
    for i in 0..dim / 2 {
        let e: f32 = (2 * i) as f32 / dim as f32;
        let inv: f32 = 1.0 / t.theta.powf(f64::from(e)) as f32;
        for p in 0..n {
            let ang: f32 = p as f32 * inv;
            for col in [i, i + dim / 2] {
                cs[p * dim + col] = f32::from_bits(u32::from(bf16_bits(ang.cos())) << 16);
                sn[p * dim + col] = f32::from_bits(u32::from(bf16_bits(ang.sin())) << 16);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors lm.zig:191 "argmax: the first of equal logits, a NaN first".
    #[test]
    fn argmax_gives_the_first_of_equal_logits_and_a_nan_first() {
        assert_eq!(argmax(&[0x3f80, 0x4000, 0x4000]), 1);
        assert_eq!(argmax(&[0x3f80, 0x4000, 0x7fc0]), 2);
    }

    /// Mirrors lm.zig:196 "margin: the lead over the runner-up".
    #[test]
    fn margin_gives_the_lead_over_the_runner_up() {
        assert_eq!(margin(&[0x3f80, 0x4000, 0x3f80], 1), 1.0);
    }

    /// Mirrors lm.zig:200 "ropeTables: position 0 is cos 1, sin 0; the halves repeat".
    #[test]
    fn rope_tables_position_zero_is_cos_one_sin_zero_and_halves_repeat() {
        let t = Text {
            hidden: 8,
            layers: 1,
            heads: 1,
            kv_heads: 1,
            head_dim: 4,
            intermediate: 8,
            vocab: 4,
            eps: 1e-6,
            theta: 1e6,
            context: 8,
        };
        let mut cs = [0f32; 8];
        let mut sn = [0f32; 8];
        rope_tables(t, &mut cs, &mut sn, 2);
        assert_eq!(cs[0..4], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(sn[0], 0.0);
        assert_eq!(cs[4], cs[6]);
    }
}
