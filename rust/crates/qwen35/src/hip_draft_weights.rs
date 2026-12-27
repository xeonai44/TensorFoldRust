//! The DFlash2 drafter's host quantization: bf16 projections quantized to
//! MLX affine-4 g64 on the host, in the layout the HIP MLX projections read.
//!
//! Host subset of `zig/src/families/qwen3_5/backend/hip/draft/weights.zig`
//! (the `Shape`, `Quantized` and `quantize` pieces) and its `weights_test.zig`
//! (five tests). Checkpoint loading and device upload stay device-bound gaps.

use tensorfold_core::quant::convert;
use tensorfold_core::quant::mlx_dequant;
use tensorfold_core::quant::types::{DType, Tensor};

use crate::hip_draft_config::Config;

/// Why the host quantizer refused a projection (`weights.zig`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantError {
    BadDraftShape,
    BadDraftWeights,
}

impl std::fmt::Display for QuantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            QuantError::BadDraftShape => "BadDraftShape",
            QuantError::BadDraftWeights => "BadDraftWeights",
        })
    }
}

impl std::error::Error for QuantError {}

/// What the loader's weights are shaped as (`weights.zig:52  pub const Shape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub vocab: usize,
    pub q_width: usize,
    pub kv_width: usize,
    pub head_dim: usize,
    pub dynamic: usize,
    pub rank: usize,
    pub taps: usize,
}

impl Shape {
    /// Upstream: `weights.zig:66  pub fn of`.
    #[must_use]
    pub fn of(c: &Config) -> Shape {
        Shape {
            hidden: c.hidden,
            intermediate: c.intermediate,
            layers: c.layers,
            vocab: c.vocab,
            q_width: c.q_width(),
            kv_width: c.kv_width(),
            head_dim: c.head_dim,
            dynamic: c.dynamic(),
            rank: c.rank,
            taps: c.n_taps,
        }
    }
}

/// One `(n, k)` projection in MLX's affine layout: words `(n, k / 8)`
/// low-nibble first, tables `(n, k / 64)` bf16 (`weights.zig:108  Quantized`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quantized {
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
    pub n: usize,
    pub k: usize,
    /// Tensor shapes kept so [`Quantized::host`] can borrow them (port-added
    /// layout detail; upstream spells them inline in `host`).
    word_shape: [usize; 2],
    table_shape: [usize; 2],
}

fn bf16(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

impl Quantized {
    /// The tensors as an MLX checkpoint stores them, which the HIP MLX format
    /// uploads as they are (`weights.zig:120  host`).
    #[must_use]
    pub fn host(&self) -> mlx_dequant::Host<'_> {
        let g = self.k / 64;
        assert_eq!([self.n, self.k / 8], self.word_shape);
        assert_eq!([self.n, g], self.table_shape);
        // SAFETY: `u32` and `u16` have no padding or invalid bit patterns, so
        // their slices are valid byte views of exactly `len * size_of` bytes;
        // the returned host borrows `self` for the same lifetime.
        let bytes = |ptr: *const u8, len: usize| -> &[u8] {
            unsafe { std::slice::from_raw_parts(ptr, len) }
        };
        mlx_dequant::Host {
            words: Tensor {
                dtype: DType::I32,
                shape: &self.word_shape,
                data: bytes(
                    self.words.as_ptr().cast::<u8>(),
                    self.words.len() * std::mem::size_of::<u32>(),
                ),
            },
            scales: Tensor {
                dtype: DType::BF16,
                shape: &self.table_shape,
                data: bytes(
                    self.scales.as_ptr().cast::<u8>(),
                    self.scales.len() * std::mem::size_of::<u16>(),
                ),
            },
            biases: Tensor {
                dtype: DType::BF16,
                shape: &self.table_shape,
                data: bytes(
                    self.biases.as_ptr().cast::<u8>(),
                    self.biases.len() * std::mem::size_of::<u16>(),
                ),
            },
            bits: 4,
            group: 64,
        }
    }
}

/// MLX affine-4, group 64: scale bf16((max - min) / 15), bias bf16(min),
/// nibbles round((w - bias) / scale), low first (`weights.zig:128  quantize`).
///
/// # Errors
/// [`QuantError::BadDraftShape`] for an empty or non-grouped shape,
/// [`QuantError::BadDraftWeights`] for a non-finite input.
pub fn quantize(w: &[u16], n: usize, k: usize) -> Result<Quantized, QuantError> {
    let Some(total) = n.checked_mul(k) else {
        return Err(QuantError::BadDraftShape);
    };
    if n == 0 || k == 0 || k % 64 != 0 || w.len() != total {
        return Err(QuantError::BadDraftShape);
    }
    let groups = k / 64;
    let mut words = vec![0u32; n * k / 8];
    let mut scales = vec![0u16; n * groups];
    let mut biases = vec![0u16; n * groups];
    for r in 0..n {
        for g in 0..groups {
            let row = &w[r * k + g * 64..][..64];
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &h in row {
                let x = bf16(h);
                if !x.is_finite() {
                    return Err(QuantError::BadDraftWeights);
                }
                lo = lo.min(x);
                hi = hi.max(x);
            }
            let scale = convert::bf16((hi - lo) / 15.0);
            let bias = convert::bf16(lo);
            scales[r * groups + g] = scale;
            biases[r * groups + g] = bias;
            let s = bf16(scale);
            let b = bf16(bias);
            let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
            for j in 0..8 {
                let mut word: u32 = 0;
                for i in 0..8 {
                    let q = ((bf16(row[j * 8 + i]) - b) * inv)
                        .round()
                        .clamp(0.0, 15.0);
                    word |= (q as u32) << (4 * i);
                }
                words[(r * k + g * 64) / 8 + j] = word;
            }
        }
    }
    Ok(Quantized {
        words,
        scales,
        biases,
        n,
        k,
        word_shape: [n, k / 8],
        table_shape: [n, groups],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip_draft_config::MAX_LAYERS;

    /// The MLX rule written out once more: f32 min and max, bf16 scale and
    /// bias, codes from the rounded tables (`weights_test.zig:15 expected`).
    fn expected(w: &[u16], n: usize, k: usize, words: &mut [u32], scales: &mut [u16], biases: &mut [u16]) {
        words.fill(0);
        for r in 0..n {
            for g in 0..k / 64 {
                let row = &w[r * k + g * 64..][..64];
                let mut lo = bf16(row[0]);
                let mut hi = lo;
                for &h in row {
                    lo = lo.min(bf16(h));
                    hi = hi.max(bf16(h));
                }
                let s = convert::bf16((hi - lo) / 15.0);
                let b = convert::bf16(lo);
                scales[r * k / 64 + g] = s;
                biases[r * k / 64 + g] = b;
                let inv: f32 = if bf16(s) == 0.0 { 0.0 } else { 1.0 / bf16(s) };
                for (i, &h) in row.iter().enumerate() {
                    let q = ((bf16(h) - bf16(b)) * inv).round().clamp(0.0, 15.0) as u32;
                    let at = r * k + g * 64 + i;
                    words[at / 8] |= q << (4 * (at % 8));
                }
            }
        }
    }

    /// Mirrors `weights_test.zig:38` test "a hand-checked group: codes 0..15 low nibble first, scale 0.5, bias -1; a flat group has scale 0".
    #[test]
    fn draft_weights_hand_checked_group() {
        let mut w = [0u16; 128];
        for (i, h) in w[..64].iter_mut().enumerate() {
            *h = convert::bf16(-1.0 + 0.5 * (i % 16) as f32);
        }
        w[64..].fill(0x3f80);
        let q = quantize(&w, 1, 128).unwrap();
        assert_eq!([0x3f00, 0], q.scales[..]);
        assert_eq!([0xbf80, 0x3f80], q.biases[..]);
        for (j, &word) in q.words[..8].iter().enumerate() {
            assert_eq!(if j % 2 == 0 { 0x76543210 } else { 0xfedcba98 }, word);
        }
        for &word in &q.words[8..] {
            assert_eq!(0, word);
        }
    }

    /// Mirrors `weights_test.zig:51` test "random bf16 rows quantize to the MLX rule's bytes and dequantize within the affine bound".
    /// Port-adapted: a deterministic SplitMix64 replaces Zig's DefaultPrng.
    #[test]
    fn draft_weights_random_rows_match_mlx_rule() {
        let n = 5;
        let k = 192;
        let mut state: u64 = 0xD1A5;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut w = [0u16; 5 * 192];
        for h in &mut w {
            let unit = (next() >> 11) as f32 / (1u64 << 53) as f32;
            *h = convert::bf16((unit - 0.5) * 0.2);
        }
        let q = quantize(&w, n, k).unwrap();
        let mut words = [0u32; 5 * 192 / 8];
        let mut scales = [0u16; 5 * 192 / 64];
        let mut biases = [0u16; 5 * 192 / 64];
        expected(&w, n, k, &mut words, &mut scales, &mut biases);
        assert_eq!(words[..], q.words[..]);
        assert_eq!(scales[..], q.scales[..]);
        assert_eq!(biases[..], q.biases[..]);
        // the HIP MLX format's own fp64 dequantization reads the codes back: the layout is the one its kernels take
        let h = q.host();
        assert_eq!(n * k, mlx_dequant::elements(&h));
        let mut deq = [0f64; 5 * 192];
        mlx_dequant::reference(&h, &mut deq).unwrap();
        for r in 0..n {
            for g in 0..k / 64 {
                let row = &w[r * k + g * 64..][..64];
                let mut lo = bf16(row[0]) as f64;
                let mut hi = lo;
                for &x in row {
                    lo = lo.min(bf16(x) as f64);
                    hi = hi.max(bf16(x) as f64);
                }
                let s = bf16(q.scales[r * k / 64 + g]) as f64;
                let b = bf16(q.biases[r * k / 64 + g]) as f64;
                let bound = s / 2.0 + 15.0 * (s - (hi - lo) / 15.0).abs() + (lo - b).abs() + 1e-9;
                for (i, &x) in row.iter().enumerate() {
                    assert!((deq[r * k + g * 64 + i] - bf16(x) as f64).abs() <= bound);
                }
            }
        }
    }

    /// Mirrors `weights_test.zig:87` test "a group holding an infinity or a NaN is refused".
    #[test]
    fn draft_weights_refuses_non_finite_group() {
        for bad in [0x7f80u16, 0xff80, 0x7fc0] {
            let mut w = [0x3f80u16; 128];
            w[69] = bad;
            assert_eq!(Err(QuantError::BadDraftWeights), quantize(&w, 1, 128));
        }
    }

    /// Mirrors `weights_test.zig:95` test "a projection whose inputs are not whole groups of 64, or with no rows, is refused".
    #[test]
    fn draft_weights_refuses_bad_shape() {
        let w = [0x3f80u16; 96];
        assert_eq!(Err(QuantError::BadDraftShape), quantize(&w, 1, 96));
        assert_eq!(Err(QuantError::BadDraftShape), quantize(&w, 0, 64));
        assert_eq!(Err(QuantError::BadDraftShape), quantize(&w[..64], 2, 64));
    }

    /// Mirrors `weights_test.zig:102` test "the loader's shape follows the drafter config".
    #[test]
    fn draft_weights_shape_follows_config() {
        let c = Config {
            hidden: 5120,
            intermediate: 17408,
            layers: 5,
            vocab: 248320,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            block: 16,
            mask: 0,
            window: 0,
            group: 16,
            rank: 256,
            topk: 0,
            eps: 0.0,
            theta: 0.0,
            taps: [0; MAX_LAYERS],
            n_taps: 5,
        };
        let s = Shape::of(&c);
        assert_eq!(4096, s.q_width);
        assert_eq!(1024, s.kv_width);
        assert_eq!(1280, s.dynamic);
        assert_eq!(5, s.taps);
    }
}
