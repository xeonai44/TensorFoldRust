//! DSpine's code bridge on the device: host sizing and bf16 projection/table
//! quantization for the read, write, gate, sender and table tensors.
//!
//! Host subset of `zig/src/families/qwen3_5/cuda_dspine_weights.zig` (113
//! lines): `affine4` layout/packed/raw byte sizing (from `cuda_draft_weights.zig`
//! `:59`, `:65`, `:94`), `total` (`:41`), the load staging bound (`:58`), the
//! host MLX affine-4 quantizer (`cuda_draft_weights.zig:94` `quantize`) and
//! the host BF16 table rows of `table` (`:93`-`:97`), plus the version tensor
//! names checked before any device work (`:55`).
//!
//! Labelled adaptations:
//! - Sizing uses safe checked arithmetic only where upstream `usize`
//!   multiplication is assumed in range; the public formulas preserve
//!   upstream order and byte counts.
//! - `quantize` returns a named refusal for a malformed shape, a length
//!   mismatch or a non-finite group (Zig's `@intFromFloat` on NaN/overflow
//!   would trap); finite inputs follow the upstream rule exactly.
//! - Device `Bridge` allocation, checkpoint `load`, uploads, `project` and
//!   the transpose launch stay device gaps.

use tensorfold_core::bf16_round;

use crate::cuda_draft_config::Config;
use crate::loop_weights::aligned;

/// The checkpoint tensor prefix for the bridge (`cuda_dspine_weights.zig:13`).
pub const PREFIX: &str = "selected_prefix_bridge.";

/// The bridge's fixed per-layer arrays (`cuda_dspine_weights.zig:16`-`:17`).
pub const SLOTS: usize = 8;

/// The version tensors the load expects to read as `i64` scalar `1`
/// (`cuda_dspine_weights.zig:55`).
pub const VERSION_TENSORS: [&str; 4] = [
    "draft_block_causal_version",
    "last_write_refine_version",
    "selected_prefix_bridge.independent_write_version",
    "selected_prefix_bridge.terminal_disabled_version",
];

/// The bridge's `Affine4.layout` tiled sizes (`zig/src/cuda/qlinear.zig:29`):
/// output rows padded to 128, then words, scales and biases' byte counts.
///
/// Upstream: `cuda_draft_weights.zig:60` uses `Affine4.layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub npad: usize,
    pub words: usize,
    pub scales: usize,
}

#[must_use]
pub fn affine4_layout(n: usize, k: usize) -> Layout {
    let npad = n.div_ceil(128) * 128;
    Layout {
        npad,
        words: npad * k / 2,
        scales: k / 64 * npad * 2,
    }
}

/// Device bytes of one projection's tiled words and both tables
/// (`cuda_draft_weights.zig:59` `packedBytes`).
#[must_use]
pub fn packed_bytes(n: usize, k: usize) -> usize {
    let l = affine4_layout(n, k);
    aligned(l.words) + 2 * aligned(l.scales)
}

/// One projection's quantized words, scales and biases staged back to back
/// (`cuda_draft_weights.zig:65` `rawBytes`).
#[must_use]
pub fn raw_bytes(n: usize, k: usize) -> usize {
    n * k / 2 + 2 * (n * k / 64 * 2)
}

/// Device bytes of the bridge arena: every read and write slot, the gate and
/// sender projections, the gate bias, the codebook and the TG table
/// (`cuda_dspine_weights.zig:41` `total`).
#[must_use]
pub fn total(c: &Config) -> usize {
    let layers = c.layers;
    layers * packed_bytes(c.code, c.hidden)
        + layers * packed_bytes(c.hidden, c.rank)
        + packed_bytes(c.rank, c.code)
        + packed_bytes(2 * c.rank, c.code)
        + aligned(c.rank * 2)
        + aligned(c.vocab * c.code * 2)
        + aligned(c.vocab * c.rank * 2)
}

/// The largest projection the bridge load stages at once
/// (`cuda_dspine_weights.zig:58`-`:60`).
#[must_use]
pub fn stage_bytes(c: &Config) -> usize {
    raw_bytes(c.code, c.hidden)
        .max(raw_bytes(c.hidden, c.rank))
        .max(raw_bytes(2 * c.rank, c.code))
}

/// The host quantizer's refusals. Upstream `cuda_draft_weights.zig` relies
/// on allocation and the loaded bf16 rows being valid; the safe host form
/// names a bad shape or a non-finite group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadDraftShape,
    BadDraftWeights,
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadDraftShape => "BadDraftShape",
            Error::BadDraftWeights => "BadDraftWeights",
            Error::UnexpectedTensor => "UnexpectedTensor",
        })
    }
}

impl std::error::Error for Error {}

/// One `(n, k)` projection in MLX affine-4 g64 layout: words `(n, k / 8)`
/// low-nibble first, scales and biases `(n, k / 64)` bf16
/// (`cuda_draft_weights.zig:94` `quantize`'s result).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quantized {
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
    pub n: usize,
    pub k: usize,
}

fn bf16_value(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// MLX affine-4, group 64: scale bf16((max - min) / 15), bias bf16(min),
/// nibbles round((w - bias) / scale), low first
/// (`cuda_draft_weights.zig:94` `quantize`).
///
/// # Errors
/// [`Error::BadDraftShape`] for an empty, non-group-of-64 or mismatched
/// shape, [`Error::BadDraftWeights`] for a non-finite input group.
pub fn quantize(w: &[u16], n: usize, k: usize) -> Result<Quantized, Error> {
    let Some(elements) = n.checked_mul(k) else {
        return Err(Error::BadDraftShape);
    };
    if n == 0 || k == 0 || k % 64 != 0 || w.len() != elements {
        return Err(Error::BadDraftShape);
    }
    let groups = k / 64;
    let mut words = vec![0u32; elements / 8];
    let mut scales = vec![0u16; n * groups];
    let mut biases = vec![0u16; n * groups];
    for r in 0..n {
        for g in 0..groups {
            let row = &w[r * k + g * 64..][..64];
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &h in row {
                let x = bf16_value(h);
                if !x.is_finite() {
                    return Err(Error::BadDraftWeights);
                }
                lo = lo.min(x);
                hi = hi.max(x);
            }
            let scale = bf16_round::bits((hi - lo) / 15.0);
            let bias = bf16_round::bits(lo);
            scales[r * groups + g] = scale;
            biases[r * groups + g] = bias;
            let s = bf16_value(scale);
            let b = bf16_value(bias);
            let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
            for j in 0..8 {
                let mut word: u32 = 0;
                for i in 0..8 {
                    let q = ((bf16_value(row[j * 8 + i]) - b) * inv)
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
    })
}

/// The host TG rows: `rows[k * hidden + h] = bf16(bf16(norm[h]) *
/// bf16(w[h * rank + k]))`, the target head over `rank` rows transposed to
/// vocab rows before the device projection and transpose
/// (`cuda_dspine_weights.zig:93`-`:97` `table`).
///
/// # Errors
/// [`Error::UnexpectedTensor`] when `norm` is not `hidden` long or `w` is
/// not `hidden * rank` bf16 values.
pub fn table_rows(norm: &[u16], w: &[u16], rank: usize, hidden: usize) -> Result<Vec<u16>, Error> {
    let Some(total) = rank.checked_mul(hidden) else {
        return Err(Error::UnexpectedTensor);
    };
    if norm.len() != hidden || w.len() != total {
        return Err(Error::UnexpectedTensor);
    }
    let mut rows = vec![0u16; total];
    for k in 0..rank {
        for h in 0..hidden {
            rows[k * hidden + h] =
                bf16_round::bits(bf16_value(norm[h]) * bf16_value(w[h * rank + k]));
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_draft_config::Kind;

    fn dspine_27b() -> Config {
        Config {
            hidden: 5120,
            intermediate: 17408,
            layers: 5,
            vocab: 248320,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            block: 16,
            mask: 248070,
            window: 8192,
            group: 16,
            rank: 512,
            topk: 16,
            eps: 1e-6,
            theta: 10_000_000.0,
            taps: [1, 16, 31, 46, 61, 0, 0, 0],
            n_taps: 5,
            kind: Kind::Dspine,
            code: 1024,
            bridge_eps: 1e-6,
        }
    }

    /// Port-added (upstream `cuda_dspine_weights.zig` has no inline tests):
    /// the tiled layout, packed/raw byte formulas, the 27B bridge arena
    /// total and the load staging bound pinned against the formula's values.
    #[test]
    fn bridge_sizing_matches_the_affine4_layout_and_27b_total() {
        let l = affine4_layout(1024, 5120);
        assert_eq!((l.npad, l.words, l.scales), (1024, 2_621_440, 163_840));
        assert_eq!(2_949_120, packed_bytes(1024, 5120));
        // a 129-row projection pads to 256 rows for its words and tables
        let padded = affine4_layout(129, 256);
        assert_eq!(
            (padded.npad, padded.words, padded.scales),
            (256, 32_768, 2_048)
        );
        assert_eq!(32_768 + 2 * 2_048, packed_bytes(129, 256));
        // raw bytes: n*k/2 words plus two bf16 tables of n*k/64 entries
        assert_eq!(
            1024 * 5120 / 2 + 2 * (1024 * 5120 / 64 * 2),
            raw_bytes(1024, 5120)
        );
        assert_eq!(294_912, raw_bytes(512, 1024));

        let c = dspine_27b();
        assert_eq!(785_843_200, total(&c));
        assert_eq!(2_949_120, stage_bytes(&c));
        let mut empty = c;
        empty.layers = 0;
        empty.vocab = 0;
        assert_eq!(
            total(&empty),
            packed_bytes(c.rank, c.code) + packed_bytes(2 * c.rank, c.code) + aligned(c.rank * 2)
        );
        assert_eq!(SLOTS, 8);
        assert_eq!(PREFIX, "selected_prefix_bridge.");
        assert_eq!(
            VERSION_TENSORS[2],
            "selected_prefix_bridge.independent_write_version"
        );
        assert_eq!(
            VERSION_TENSORS[3],
            "selected_prefix_bridge.terminal_disabled_version"
        );
    }

    fn expected_quantize(w: &[u16], n: usize, k: usize) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
        let groups = k / 64;
        let mut words = vec![0u32; n * k / 8];
        let mut scales = vec![0u16; n * groups];
        let mut biases = vec![0u16; n * groups];
        for r in 0..n {
            for g in 0..groups {
                let row = &w[r * k + g * 64..][..64];
                let mut lo = bf16_value(row[0]);
                let mut hi = lo;
                for &h in row {
                    lo = lo.min(bf16_value(h));
                    hi = hi.max(bf16_value(h));
                }
                let s = bf16_round::bits((hi - lo) / 15.0);
                let b = bf16_round::bits(lo);
                scales[r * k / 64 + g] = s;
                biases[r * k / 64 + g] = b;
                let inv = if bf16_value(s) == 0.0 {
                    0.0
                } else {
                    1.0 / bf16_value(s)
                };
                for (i, &h) in row.iter().enumerate() {
                    let q = ((bf16_value(h) - bf16_value(b)) * inv)
                        .round()
                        .clamp(0.0, 15.0) as u32;
                    let at = r * k + g * 64 + i;
                    words[at / 8] |= q << (4 * (at % 8));
                }
            }
        }
        (words, scales, biases)
    }

    /// Port-added: deterministic bf16 rows match the MLX affine-4 g64 rule's
    /// words, scales and biases; a zero group quantizes to zero codes.
    #[test]
    fn affine4_quantization_follows_the_mlx_rounding_rule() {
        let (n, k) = (5usize, 192usize);
        let mut state = 0xD1A5u64;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut w = vec![0u16; n * k];
        for h in &mut w {
            let unit = (next() >> 11) as f32 / (1u64 << 53) as f32;
            *h = bf16_round::bits((unit - 0.5) * 0.2);
        }
        let q = quantize(&w, n, k).expect("finite rows quantize");
        let (words, scales, biases) = expected_quantize(&w, n, k);
        assert_eq!(q.words, words);
        assert_eq!(q.scales, scales);
        assert_eq!(q.biases, biases);
        assert_eq!((q.n, q.k), (n, k));
        // every group has a finite bf16 table and nonzero rows use codes
        assert_eq!(q.words.len(), n * k / 8);
        assert!(q.words.iter().any(|&word| word != 0));
        assert!(q.scales.iter().all(|&h| bf16_value(h).is_finite()));
        assert!(q.biases.iter().all(|&h| bf16_value(h).is_finite()));

        let zero = quantize(&[0u16; 128], 1, 128).unwrap();
        assert!(zero.words.iter().all(|&word| word == 0));
        assert!(zero.scales.iter().all(|&h| h == 0));
        assert!(zero.biases.iter().all(|&h| h == 0));

        let w = [0x3f80u16; 64];
        let one = quantize(&w, 1, 64).unwrap();
        assert_eq!(one.scales, vec![0]);
        assert_eq!(one.biases, vec![0x3f80]);
        assert!(one.words.iter().all(|&word| word == 0));
    }

    /// Port-added: malformed shapes and non-finite groups are refused by
    /// name, keeping the host quantizer panic-free.
    #[test]
    fn affine4_quantization_refuses_bad_shapes_and_non_finite_groups() {
        assert_eq!(quantize(&[], 0, 64), Err(Error::BadDraftShape));
        assert_eq!(quantize(&[0u16; 96], 1, 96), Err(Error::BadDraftShape));
        assert_eq!(quantize(&[0u16; 64], 2, 64), Err(Error::BadDraftShape));
        assert_eq!(
            quantize(&[0u16; 64], usize::MAX, usize::MAX),
            Err(Error::BadDraftShape)
        );
        for bad in [0x7f80u16, 0xff80, 0x7fc0] {
            let mut w = [0x3f80u16; 128];
            w[69] = bad;
            assert_eq!(quantize(&w, 1, 128), Err(Error::BadDraftWeights));
        }
    }

    /// Port-added: the TG rows are the target head over `rank` rows,
    /// `bf16(norm[h] * W[h, k])`, stored k-major by hidden width.
    #[test]
    fn table_rows_transpose_the_rank_weighted_norm_products() {
        let one = bf16_round::bits(1.0);
        let two = bf16_round::bits(2.0);
        let three = bf16_round::bits(3.0);
        let four = bf16_round::bits(4.0);
        let half = bf16_round::bits(0.5);
        let quarter = bf16_round::bits(0.25);
        let norm = [one, two, one, half];
        // hidden rows h = 0..4, each rank = 3 wide
        let w = [
            one, two, three, // h = 0
            half, one, two, // h = 1
            one, one, one, // h = 2
            two, half, one, // h = 3
        ];
        let rows = table_rows(&norm, &w, 3, 4).expect("table rows");
        assert_eq!(
            rows,
            vec![
                one, one, one, one, // k = 0
                two, two, one, quarter, // k = 1
                three, four, one, half, // k = 2
            ]
        );
        assert_eq!(
            table_rows(&norm, &w[..11], 3, 4),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(
            table_rows(&norm[..3], &w, 3, 4),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(
            table_rows(&norm, &w, usize::MAX, 4),
            Err(Error::UnexpectedTensor)
        );
    }
}
