//! Host byte accounting and MLX affine-4 quantization for the DFlash2
//! drafter's weights before the CUDA device upload.
//!
//! Port of the pure host half of
//! `zig/src/families/qwen3_5/cuda_draft_weights.zig` (lines 1-137 of 277):
//! `Shape` (`:57`), `packedBytes` (`:59`), `rawBytes` (`:65`), `stageBytes`
//! (`:70`), `total` (`:78`), `bf16`/`toBf16` (`:86`/`:91`) and the host
//! `quantize` (`:94`). The device loader (`load`, `linear`, `linearRows`,
//! `vector`, `hostBf16`) and its device buffers/uploads/kernels stay with the
//! unported CUDA drafter.
//!
//! Labelled adaptations: `Affine4.layout` arithmetic is reused from
//! [`crate::cuda_weights::packed_bytes`] (`zig/src/cuda/qlinear.zig:29-33`),
//! and `quantize` returns a checked [`DraftWeightsError::UnexpectedTensor`]
//! for a short/odd-shaped row slice instead of trapping on bounds; checked
//! multiplications and additions return [`DraftWeightsError::ShapeOverflow`].
//! All allocations are owned `Vec`s (no fallible allocator seam).
//!
//! Upstream walks: `cuda_draft_weights.zig:235` mirrored; `:250` is the
//! exhaustive `core.bf16_round.bits` oracle already covered by the core
//! `bf16_round` tests, with a bounded boundary check added here.

use tensorfold_core::bf16_round;

use crate::cuda_weights;
use crate::loop_weights::aligned;

/// The drafter's widths the loader needs (`cuda_draft_weights.zig:57 Shape`).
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
    pub dflash2: bool,
}

impl Default for Shape {
    fn default() -> Self {
        Shape {
            hidden: 0,
            intermediate: 0,
            layers: 0,
            vocab: 0,
            q_width: 0,
            kv_width: 0,
            head_dim: 0,
            dynamic: 0,
            rank: 0,
            taps: 0,
            dflash2: true,
        }
    }
}

/// Why a host sizing or quantization input is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftWeightsError {
    UnexpectedTensor,
    ShapeOverflow,
}

impl std::fmt::Display for DraftWeightsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DraftWeightsError::UnexpectedTensor => "UnexpectedTensor",
            DraftWeightsError::ShapeOverflow => "StageTooSmall",
        })
    }
}

impl std::error::Error for DraftWeightsError {}

/// The quantized MLX affine-4 rows, scales and biases
/// (`cuda_draft_weights.zig:94 quantize`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quantized {
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
}

/// The MLX affine-4 group's bias/scale rounding helper
/// (`cuda_draft_weights.zig:86 bf16`).
#[must_use]
pub fn bf16(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// Round to nearest even (`cuda_draft_weights.zig:91 toBf16` is core's bits).
#[must_use]
pub fn to_bf16(v: f32) -> u16 {
    bf16_round::bits(v)
}

/// One projection's quantized words, scales and biases as `linear` stages them,
/// back to back (`cuda_draft_weights.zig:59 packedBytes`).
#[must_use]
pub fn packed_bytes(n: usize, k: usize) -> usize {
    cuda_weights::packed_bytes(n, k, 4)
}

/// The checkpoint's own bytes of an n-by-k BF16 projection
/// (`cuda_draft_weights.zig:65 rawBytes`).
#[must_use]
pub fn raw_bytes(n: usize, k: usize) -> usize {
    n * k / 2 + 2 * (n * k / 64 * 2)
}

/// The largest projection `load` stages (`cuda_draft_weights.zig:70 stageBytes`).
#[must_use]
pub fn stage_bytes(s: &Shape) -> usize {
    let mut most: usize = 0;
    let shapes = [
        [s.hidden, s.taps * s.hidden],
        [s.rank, s.hidden],
        [s.q_width, s.hidden],
        [s.kv_width, s.hidden],
        [s.hidden, s.q_width],
        [s.intermediate, s.hidden],
        [s.hidden, s.intermediate],
        [s.dynamic, s.hidden],
    ];
    for [n, k] in shapes {
        most = most.max(raw_bytes(n, k));
    }
    most
}

/// Device bytes of everything `load` packs (`cuda_draft_weights.zig:78 total`).
///
/// # Errors
/// [`DraftWeightsError::ShapeOverflow`] if a byte total overflows `usize`.
pub fn total(s: &Shape) -> Result<usize, DraftWeightsError> {
    let add = |a: usize, b: usize| a.checked_add(b).ok_or(DraftWeightsError::ShapeOverflow);
    let mul = |a: usize, b: usize| a.checked_mul(b).ok_or(DraftWeightsError::ShapeOverflow);
    let mut t = add(
        packed_bytes(s.hidden, s.taps * s.hidden),
        mul(2, aligned(s.hidden * 2))?,
    )?;
    let mut per_layer = mul(2, aligned(s.hidden * 2))?;
    per_layer = add(per_layer, packed_bytes(s.q_width, s.hidden))?;
    per_layer = add(per_layer, mul(2, packed_bytes(s.kv_width, s.hidden))?)?;
    per_layer = add(per_layer, packed_bytes(s.hidden, s.q_width))?;
    per_layer = add(per_layer, mul(2, aligned(s.head_dim * 2))?)?;
    per_layer = add(per_layer, mul(2, packed_bytes(s.intermediate, s.hidden))?)?;
    per_layer = add(per_layer, packed_bytes(s.hidden, s.intermediate))?;
    t = add(t, mul(s.layers, per_layer)?)?;
    if s.dflash2 {
        t = add(t, packed_bytes(s.rank, s.hidden))?;
        let mut extra = mul(2, packed_bytes(s.dynamic, s.hidden))?;
        let aligned_block = aligned(mul(4, s.hidden * 2)?);
        extra = add(extra, mul(2, aligned_block)?)?;
        t = add(t, mul(s.layers, extra)?)?;
    }
    Ok(t)
}

/// MLX affine-4, group 64: scale bf16((max - min) / 15), bias bf16(min),
/// nibbles round((w - bias) / scale), low first (`cuda_draft_weights.zig:94 quantize`).
///
/// # Errors
/// [`DraftWeightsError::UnexpectedTensor`] for a row slice not `n * k` or a
/// width not a multiple of 64; [`DraftWeightsError::ShapeOverflow`] for a
/// shape whose element counts overflow `usize`.
pub fn quantize(w: &[u16], n: usize, k: usize) -> Result<Quantized, DraftWeightsError> {
    if k % 64 != 0 {
        return Err(DraftWeightsError::UnexpectedTensor);
    }
    let count = n.checked_mul(k).ok_or(DraftWeightsError::ShapeOverflow)?;
    if w.len() != count {
        return Err(DraftWeightsError::UnexpectedTensor);
    }
    let groups = k / 64;
    let word_count = n
        .checked_mul(k / 8)
        .ok_or(DraftWeightsError::ShapeOverflow)?;
    let scale_count = n
        .checked_mul(groups)
        .ok_or(DraftWeightsError::ShapeOverflow)?;
    let mut words = vec![0u32; word_count];
    let mut scales = vec![0u16; scale_count];
    let mut biases = vec![0u16; scale_count];
    for r in 0..n {
        for g in 0..groups {
            let row = &w[r * k + g * 64..][..64];
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &h in row {
                let x = bf16(h);
                lo = lo.min(x);
                hi = hi.max(x);
            }
            let scale = to_bf16((hi - lo) / 15.0);
            let bias = to_bf16(lo);
            scales[r * groups + g] = scale;
            biases[r * groups + g] = bias;
            let s = bf16(scale);
            let b = bf16(bias);
            let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
            for j in 0..8 {
                let mut word: u32 = 0;
                for i in 0..8 {
                    let q = ((bf16(row[j * 8 + i]) - b) * inv).round().clamp(0.0, 15.0);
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_draft_weights.zig:235  test "bf16 rounding of a quantized group's scale and bias"`.
    #[test]
    fn bf16_rounding_of_a_quantized_groups_scale_and_bias() {
        assert_eq!(to_bf16(1.0), 0x3f80);
        assert_eq!(bf16(0x3f80), 1.0);
        let w: [u16; 64] = [0x3f80; 64]; // a flat group: scale 0, bias 1, every nibble 0
        let q = quantize(&w, 1, 64).unwrap();
        assert_eq!(q.scales[0], 0);
        assert_eq!(q.biases[0], 0x3f80);
        assert_eq!(q.words[0], 0);
    }

    /// Bounded boundary check for the `:250` exhaustive `bf16_round.bits` walk
    /// (which is already covered by the core `bf16_round` tests): zero,
    /// subnormal, infinity and tie words, and a NaN stays NaN with its sign.
    #[test]
    fn port_added_bf16_boundary_words_keep_the_core_rounding() {
        let wrapped = |x: f32| -> u16 {
            let u = x.to_bits();
            let rounding = 0x7fff + ((u >> 16) & 1);
            (u.wrapping_add(rounding) >> 16) as u16
        };
        let cases = [
            0x0000_0000u32,
            0x0000_0001,
            0x7f80_0000,
            0x8000_0000,
            0x3f80_8000,
            0x3f81_8000,
            0xffff_7fff,
        ];
        for u in cases {
            let v = f32::from_bits(u);
            assert_eq!(to_bf16(v), wrapped(v), "word {u:#010x}");
        }
        for u in [
            0x7fff_8001u32,
            0xffff_8001,
            0x7fc0_0000,
            0xffff_ffff,
            0x7f80_0001,
            0xff80_0001,
            0x7fbf_ffff,
            0xffa0_0000,
        ] {
            let h = to_bf16(f32::from_bits(u));
            assert!(bf16(h).is_nan(), "word {u:#010x}");
            assert_eq!(u >> 31, u32::from(h >> 15), "word {u:#010x}");
        }
        assert_eq!(bf16(0x8000), -0.0);
    }

    /// Port-added walk pinning the host sizing formulas against the released
    /// DFlash2 geometry and the DSpine bridge's narrower shape.
    #[test]
    fn port_added_sizing_matches_the_dflash2_and_dspine_shapes() {
        let shape = Shape {
            hidden: 2048,
            intermediate: 512,
            layers: 4,
            vocab: 248320,
            q_width: 24 * 128,
            kv_width: 4 * 128,
            head_dim: 128,
            dynamic: 128,
            rank: 64,
            taps: 4,
            dflash2: true,
        };
        // formulas from cuda_draft_weights.zig:59-84
        let packed = |n: usize, k: usize| {
            let npad = n.div_ceil(128) * 128;
            aligned(npad * k / 2) + 2 * aligned(k / 64 * npad * 2)
        };
        let raw = |n: usize, k: usize| n * k / 2 + 2 * (n * k / 64 * 2);
        assert_eq!(packed_bytes(2048, 4096), packed(2048, 4096));
        assert_eq!(packed_bytes(64, 2048), packed(64, 2048));
        assert_eq!(raw_bytes(2048, 4096), raw(2048, 4096));
        let expect_stage = [
            raw(2048, 4 * 2048),
            raw(64, 2048),
            raw(24 * 128, 2048),
            raw(4 * 128, 2048),
            raw(2048, 24 * 128),
            raw(512, 2048),
            raw(2048, 512),
            raw(128, 2048),
        ]
        .into_iter()
        .max()
        .unwrap();
        assert_eq!(stage_bytes(&shape), expect_stage);
        let per_layer = 2 * aligned(2048 * 2)
            + packed(24 * 128, 2048)
            + 2 * packed(4 * 128, 2048)
            + packed(2048, 24 * 128)
            + 2 * aligned(128 * 2)
            + 2 * packed(512, 2048)
            + packed(2048, 512);
        let base = packed(2048, 4 * 2048) + 2 * aligned(2048 * 2) + 4 * per_layer;
        let extra = packed(64, 2048) + 4 * (2 * packed(128, 2048) + 2 * aligned(4 * 2048 * 2));
        assert_eq!(total(&shape).unwrap(), base + extra);
        let dspine = Shape {
            dflash2: false,
            ..shape
        };
        assert_eq!(total(&dspine).unwrap(), base);
        assert_eq!(total(&shape).unwrap() - total(&dspine).unwrap(), extra);
    }

    /// Port-added walk: a two-row, two-group non-flat tensor quantizes each
    /// group independently, nibbles low-first, and refusals are named.
    #[test]
    fn port_added_quantize_packs_nibbles_and_refuses_bad_shapes() {
        // row 0 group 0: 64 values rising from 0 to 15 in BF16 exact steps
        // (0.5 increments), so scale is bf16(0.5) and bias 0.
        let mut w = vec![0u16; 2 * 128];
        for i in 0..64 {
            w[i] = bf16_round::bits(i as f32 * 0.5);
            w[64 + i] = bf16_round::bits(4.0);
            w[128 + i] = bf16_round::bits(i as f32 * 0.5);
            w[192 + i] = bf16_round::bits(4.0);
        }
        let q = quantize(&w, 2, 128).unwrap();
        assert_eq!(q.words.len(), 2 * 128 / 8);
        assert_eq!(q.scales.len(), 4);
        assert_eq!(q.biases.len(), 4);
        assert_eq!(q.scales[0], bf16_round::bits(31.5 / 15.0));
        assert_eq!(q.biases[0], 0);
        // group 1 is flat at 4.0: scale 0, bias 4.0, zero nibbles
        assert_eq!(q.scales[1], 0);
        assert_eq!(q.biases[1], 0x4080);
        assert_eq!(&q.words[8..16], &[0u32; 8]);
        assert_eq!(&q.words[24..32], &[0u32; 8]);
        // the first word's low nibble is 0; the highest value (31.5) maps to
        // nibble 15 in row 0 group 0's last cell.
        assert_eq!(q.words[0] & 0xf, 0);
        assert_eq!(q.words[7] >> 28, 15);
        assert_eq!(
            quantize(&w[..10], 2, 128).err(),
            Some(DraftWeightsError::UnexpectedTensor)
        );
        assert_eq!(
            quantize(&w, 2, 63).err(),
            Some(DraftWeightsError::UnexpectedTensor)
        );
        assert_eq!(
            quantize(&w, usize::MAX, 64).err(),
            Some(DraftWeightsError::ShapeOverflow)
        );
    }
}
