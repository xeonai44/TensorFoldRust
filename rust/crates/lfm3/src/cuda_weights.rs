//! LFM3's weights on CUDA: host admission, stage sizing/offsets and
//! per-scheme projection planning.
//!
//! Port of the host-only logic of `zig/src/families/lfm3/cuda_weights.zig`
//! (332 lines): `qkvg_rows`, `stage_bytes`, `mlxServed`, `scalar`, the stage
//! accounting of `Ctx.{bf16, affine, nvfp4, fp8}` and the scheme selection in
//! `load`. Device buffer allocation/upload, kernel packing, checkpoint
//! reading and `Weights.load` need a CUDA driver and are not part of this
//! slice.
//!
//! Labelled adaptations:
//! - `Ctx` methods become pure stage-layout functions (`bf16_stage`,
//!   `affine_stage`, `nvfp4_stage`, `fp8_stage`) that return byte offsets and
//!   refuse with `StageTooSmall` exactly where upstream does.
//! - `scalar` takes `(dtype_is_f32, bytes)` instead of opening a checkpoint
//!   entry, since the checkpoint/mmap layer is unported.
//! - `load`'s scheme selection becomes `admit_quantization` plus
//!   `projection_plan` helpers over the shared `Config`.

use crate::config::{
    CONV_TAPS, Config, FP8_BLOCK, HEAD_DIM, HIDDEN, INTERMEDIATE, KV_HEADS, Kind, QUERY_HEADS,
    Scheme, Width,
};

/// Rows of the stacked attention projection: q (16 x 128), k and v (4 x 128
/// each), the 16 head gates.
///
/// Upstream: `cuda_weights.zig:13  pub const qkvg_rows`.
pub const QKVG_ROWS: usize = QUERY_HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + QUERY_HEADS;

/// Bytes for conv `in`'s bf16 rows (`[3 * hidden, hidden]`).
pub const CONV_STAGE_BYTES: usize = 3 * HIDDEN * HIDDEN * 2;
/// Bytes for the FFN's stacked `w1 | w3` as bf16/FP8 (`[2 * intermediate, hidden]`).
pub const FFN_STAGE_BYTES: usize = 2 * INTERMEDIATE * HIDDEN;
/// The largest staged projection plus the 256-byte alignment slack.
///
/// Upstream: `cuda_weights.zig:72  pub const stage_bytes`.
pub const STAGE_BYTES: usize = if CONV_STAGE_BYTES > FFN_STAGE_BYTES {
    CONV_STAGE_BYTES
} else {
    FFN_STAGE_BYTES
} + 4 * 256;

/// Stage alignment between stacked tensor parts.
pub const STAGE_ALIGN: usize = 256;

/// Round `n` up to the stage's 256-byte alignment.
///
/// Upstream: `cuda_weights.zig`'s `(at + 255) / 256 * 256`.
#[must_use]
pub fn align256(n: usize) -> usize {
    n.div_ceil(STAGE_ALIGN) * STAGE_ALIGN
}

/// Why a host weight plan was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    StageTooSmall,
    UnexpectedTensor,
    UnsupportedLfm3Quantization,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::StageTooSmall => "StageTooSmall",
            Error::UnexpectedTensor => "UnexpectedTensor",
            Error::UnsupportedLfm3Quantization => "UnsupportedLfm3Quantization",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The MLX widths CUDA serves: affine 4 bits in groups of 64 everywhere
/// (6 and 8 bits, g32 and VL are refused).
///
/// Upstream: `cuda_weights.zig:212  fn mlxServed`.
#[must_use]
pub fn mlx_served(width: Width, module_overrides: bool) -> bool {
    width.bits == 4 && width.group == 64 && !module_overrides
}

/// `config`'s quantization as CUDA serves it: text only, and MLX affine only
/// at the served 4-bit g64 width.
///
/// Upstream: `cuda_weights.zig:221  load`'s config gate.
///
/// # Errors
/// [`Error::UnsupportedLfm3Quantization`] for a vision config or an MLX width
/// CUDA does not serve.
pub fn admit_quantization(config: &Config) -> Result<Scheme, Error> {
    if config.kind != Kind::Text
        || (config.scheme == Scheme::MlxAffine
            && !mlx_served(config.quant.global, !config.quant.modules.is_empty()))
    {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    Ok(config.scheme)
}

/// An fp32 tensor of one element, read little-endian.
///
/// Upstream: `cuda_weights.zig:196  fn scalar`.
///
/// # Errors
/// [`Error::UnexpectedTensor`] when the tensor is not fp32 or is not 4 bytes.
pub fn scalar(dtype_is_f32: bool, bytes: &[u8]) -> Result<f32, Error> {
    if !dtype_is_f32 || bytes.len() != 4 {
        return Err(Error::UnexpectedTensor);
    }
    Ok(f32::from_bits(u32::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3],
    ])))
}

/// A stacked bf16 projection's stage bytes and its `StageTooSmall` check.
///
/// Upstream: `cuda_weights.zig:87  Ctx.bf16`.
///
/// # Errors
/// [`Error::StageTooSmall`] when the running stacked rows' bytes pass the
/// stage.
pub fn bf16_stage(rows: &[usize], k: usize) -> Result<usize, Error> {
    let mut n: usize = 0;
    for &r in rows {
        if (n + r) * k * 2 > STAGE_BYTES {
            return Err(Error::StageTooSmall);
        }
        n += r;
    }
    Ok(n * k * 2)
}

/// The stage offsets of an MLX affine projection's three parts: words u32
/// `[n, k / 8]`, scales bf16 `[n, k / 64]`, biases bf16 `[n, k / 64]`, each
/// part 256-byte aligned.
///
/// Upstream: `cuda_weights.zig:108  Ctx.affine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineStage {
    /// Start offsets of the words, scales and biases parts.
    pub raw: [usize; 3],
    /// The aligned end offset after all three parts.
    pub end: usize,
}

/// Plan the three aligned parts of an affine-4 stacked projection.
///
/// Upstream: `cuda_weights.zig:108  Ctx.affine`.
///
/// # Errors
/// [`Error::StageTooSmall`] when any part upload passes the stage.
pub fn affine_stage(rows: &[usize], k: usize) -> Result<AffineStage, Error> {
    let specs: [(usize, usize); 3] = [
        (k / 8, 4),  // weight: u32 per k / 8 inputs
        (k / 64, 2), // scales: bf16 per k / 64
        (k / 64, 2), // biases: bf16 per k / 64
    ];
    let mut raw = [0usize; 3];
    let mut at: usize = 0;
    for (i, &(dim, width)) in specs.iter().enumerate() {
        raw[i] = at;
        for &r in rows {
            let bytes = r * dim * width;
            if at + bytes > STAGE_BYTES {
                return Err(Error::StageTooSmall);
            }
            at += bytes;
        }
        at = align256(at);
    }
    Ok(AffineStage { raw, end: at })
}

/// An NVFP4 stacked projection's stage layout: codes and block scales share
/// the stage, codes first.
///
/// Upstream: `cuda_weights.zig:139  Ctx.nvfp4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4Stage {
    pub codes_bytes: usize,
    pub blocks_bytes: usize,
    pub end: usize,
}

/// Plan an NVFP4 stacked projection's codes and scales.
///
/// Upstream: `cuda_weights.zig:139  Ctx.nvfp4`.
///
/// # Errors
/// [`Error::StageTooSmall`] when codes plus scales pass the stage.
pub fn nvfp4_stage(rows: &[usize], k: usize) -> Result<Nvfp4Stage, Error> {
    let n: usize = rows.iter().sum();
    let codes_bytes = n * k / 2;
    let blocks_bytes = n * k / 16;
    if codes_bytes + blocks_bytes > STAGE_BYTES {
        return Err(Error::StageTooSmall);
    }
    Ok(Nvfp4Stage {
        codes_bytes,
        blocks_bytes,
        end: codes_bytes + blocks_bytes,
    })
}

/// The shared tensor scale of a stacked NVFP4 weight: one scale for every
/// stacked part.
///
/// Upstream: `cuda_weights.zig:139  Ctx.nvfp4` (`global`).
///
/// # Errors
/// [`Error::UnsupportedLfm3Quantization`] when two stacked parts disagree.
pub fn nvfp4_global_scale(scales: &[f32]) -> Result<f32, Error> {
    let Some((&first, rest)) = scales.split_first() else {
        return Err(Error::UnsupportedLfm3Quantization);
    };
    if rest.iter().any(|&s| s != first) {
        return Err(Error::UnsupportedLfm3Quantization);
    }
    Ok(first)
}

/// A block FP8 stacked projection's stage bytes and block-scale count.
///
/// Upstream: `cuda_weights.zig:167  Ctx.fp8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Stage {
    pub codes_bytes: usize,
    /// Block scales (`rows / 128 * (k / 128)`) converted to fp32.
    pub blocks: usize,
}

/// Plan a block FP8 stacked projection's codes and scale blocks.
///
/// Upstream: `cuda_weights.zig:167  Ctx.fp8`.
///
/// # Errors
/// [`Error::StageTooSmall`] when the stacked codes pass the stage.
pub fn fp8_stage(rows: &[usize], k: usize) -> Result<Fp8Stage, Error> {
    let n: usize = rows.iter().sum();
    if n * k > STAGE_BYTES {
        return Err(Error::StageTooSmall);
    }
    Ok(Fp8Stage {
        codes_bytes: n * k,
        blocks: (n / FP8_BLOCK) * (k / FP8_BLOCK),
    })
}

/// One bf16 block scale widened to fp32 by its bits (`u16 << 16`).
///
/// Upstream: `cuda_weights.zig:167  Ctx.fp8`.
#[must_use]
pub fn bf16_scale_to_f32(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

/// A block FP8 projection's bf16 scales widened to fp32 in order.
///
/// Upstream: `cuda_weights.zig:167  Ctx.fp8`.
#[must_use]
pub fn fp8_scales_to_f32(scales: &[u16]) -> Vec<f32> {
    scales.iter().map(|&v| bf16_scale_to_f32(v)).collect()
}

/// How one projection is stored/packed on CUDA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjKind {
    Bf16,
    Affine,
    Nvfp4,
    Fp8,
}

/// The embedding (and tied head) plan: MLX affine tiles, otherwise a bf16
/// table and its lane copy.
///
/// Upstream: `cuda_weights.zig:247  load` embedding branch.
#[must_use]
pub fn embed_projection(scheme: Scheme) -> ProjKind {
    match scheme {
        Scheme::MlxAffine => ProjKind::Affine,
        Scheme::ModeloptNvfp4 | Scheme::Fp8Block => ProjKind::Bf16,
    }
}

/// A layer's mixer projections:
/// - MLX: conv `in`/`out` affine, attention `qkvg`/`out` affine (gate folded
///   into `qkvg`), conv kernel/norms bf16;
/// - FP8: convs bf16, attention `qkvg` FP8, `gate` bf16, `out` FP8;
/// - NVFP4: all mixer projections bf16.
///
/// Upstream: `cuda_weights.zig:247  load` mixer branch.
#[must_use]
pub fn mixer_projection(scheme: Scheme, attention: bool) -> (ProjKind, Option<ProjKind>, ProjKind) {
    match scheme {
        Scheme::MlxAffine => (ProjKind::Affine, None, ProjKind::Affine),
        Scheme::Fp8Block => {
            if attention {
                (ProjKind::Fp8, Some(ProjKind::Bf16), ProjKind::Fp8)
            } else {
                (ProjKind::Bf16, None, ProjKind::Bf16)
            }
        }
        Scheme::ModeloptNvfp4 => (ProjKind::Bf16, None, ProjKind::Bf16),
    }
}

/// The FFN `gate_up` (`w1 | w3`) and `down` (`w2`) projections: affine,
/// FP8 or NVFP4 by scheme.
///
/// Upstream: `cuda_weights.zig:312  load` FFN branch.
#[must_use]
pub fn ffn_projection(scheme: Scheme) -> (ProjKind, ProjKind) {
    let k = match scheme {
        Scheme::MlxAffine => ProjKind::Affine,
        Scheme::Fp8Block => ProjKind::Fp8,
        Scheme::ModeloptNvfp4 => ProjKind::Nvfp4,
    };
    (k, k)
}

/// The attention projection's row counts: q, k, v, gate.
///
/// Upstream: `cuda_weights.zig:280  load` attention names/rows.
#[must_use]
pub fn attention_rows() -> [usize; 4] {
    let qw = QUERY_HEADS * HEAD_DIM;
    let kw = KV_HEADS * HEAD_DIM;
    [qw, kw, kw, QUERY_HEADS]
}

/// The conv taps shape: MLX keeps `[channels, taps, 1]`, torch
/// `[channels, 1, taps]`.
///
/// Upstream: `cuda_weights.zig:273  load` (`taps`).
#[must_use]
pub fn conv_weight_shape(mlx: bool) -> [usize; 3] {
    if mlx {
        [HIDDEN, CONV_TAPS, 1]
    } else {
        [HIDDEN, 1, CONV_TAPS]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LayerType, Quant, SCHEDULE, VOCAB};
    use std::collections::HashMap;

    /// Mirrors `cuda_weights.zig:326  test "the stage holds conv in's bf16 rows and the FFN's stacked codes and scales"`.
    #[test]
    fn the_stage_holds_conv_ins_bf16_rows_and_the_ffns_stacked_codes_and_scales() {
        const {
            assert!(STAGE_BYTES >= 3 * HIDDEN * HIDDEN * 2);
            assert!(STAGE_BYTES >= 2 * INTERMEDIATE * HIDDEN);
            assert!(STAGE_BYTES >= 2 * INTERMEDIATE * HIDDEN / 2 + 2 * INTERMEDIATE * HIDDEN / 16);
            assert!(STAGE_BYTES >= QKVG_ROWS * HIDDEN * 2);
        }
        assert_eq!(QKVG_ROWS, 3088);
    }

    /// Port-added: the exact stage value and every step's stage checks/offsets.
    #[test]
    fn port_added_stage_layout_offsets_and_refusals() {
        assert_eq!(STAGE_BYTES, 2 * INTERMEDIATE * HIDDEN + 1024);
        assert_eq!(STAGE_BYTES, 31_458_304);
        assert_eq!(align256(0), 0);
        assert_eq!(align256(1), 256);
        assert_eq!(align256(256), 256);
        assert_eq!(align256(257), 512);

        // conv in bf16 rows fit; the FFN's stacked w1|w3 bf16 fits too
        assert_eq!(
            bf16_stage(&[3 * HIDDEN], HIDDEN),
            Ok(3 * HIDDEN * HIDDEN * 2)
        );
        let rows = attention_rows();
        assert_eq!(rows.iter().sum::<usize>(), QKVG_ROWS);
        assert_eq!(bf16_stage(&rows, HIDDEN), Ok(QKVG_ROWS * HIDDEN * 2));
        assert_eq!(
            bf16_stage(&[STAGE_BYTES], HIDDEN),
            Err(Error::StageTooSmall)
        );

        // affine qkvg: three aligned parts, words then scales then biases
        let a = affine_stage(&rows, HIDDEN).expect("qkvg affine fits");
        let words = QKVG_ROWS * (HIDDEN / 8) * 4;
        let scales = QKVG_ROWS * (HIDDEN / 64) * 2;
        assert_eq!(
            a.raw,
            [0, align256(words), align256(align256(words) + scales)]
        );
        assert_eq!(a.end, align256(a.raw[2] + scales));
        assert_eq!(
            affine_stage(&[STAGE_BYTES], HIDDEN),
            Err(Error::StageTooSmall)
        );

        // NVFP4 FFN gate_up: codes then block scales
        let ffn = [INTERMEDIATE, INTERMEDIATE];
        let nv = nvfp4_stage(&ffn, HIDDEN).expect("gate_up nvfp4 fits");
        let n = 2 * INTERMEDIATE;
        assert_eq!(nv.codes_bytes, n * HIDDEN / 2);
        assert_eq!(nv.blocks_bytes, n * HIDDEN / 16);
        assert_eq!(nv.end, nv.codes_bytes + nv.blocks_bytes);
        assert_eq!(
            nvfp4_stage(&[STAGE_BYTES], HIDDEN),
            Err(Error::StageTooSmall)
        );
        assert_eq!(nvfp4_global_scale(&[0.5, 0.5]), Ok(0.5));
        assert_eq!(
            nvfp4_global_scale(&[0.5, 0.25]),
            Err(Error::UnsupportedLfm3Quantization)
        );
        assert_eq!(
            nvfp4_global_scale(&[]),
            Err(Error::UnsupportedLfm3Quantization)
        );

        // block FP8 FFN gate_up fits exactly under the stage
        let fp = fp8_stage(&ffn, HIDDEN).expect("gate_up fp8 fits");
        assert_eq!(fp.codes_bytes, 31_457_280);
        assert_eq!(fp.blocks, 120 * 16);
        assert_eq!(bf16_scale_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_scale_to_f32(0x4000), 2.0);
        assert_eq!(fp8_scales_to_f32(&[0x3f80, 0x4000]), vec![1.0f32, 2.0]);
        assert_eq!(fp8_stage(&[STAGE_BYTES], HIDDEN), Err(Error::StageTooSmall));
    }

    /// Port-added: CUDA quantization admission, scalar parsing and the
    /// per-scheme projection choices from `load`.
    #[test]
    fn port_added_admission_scalar_and_projection_planning() {
        let mut config = Config {
            quant: Quant {
                global: Width { bits: 4, group: 64 },
                modules: HashMap::new(),
            },
            ..Config::default()
        };
        assert!(mlx_served(config.quant.global, false));
        assert!(!mlx_served(Width { bits: 6, group: 64 }, false));
        assert!(!mlx_served(Width { bits: 4, group: 32 }, false));
        assert!(!mlx_served(config.quant.global, true));
        assert_eq!(admit_quantization(&config), Ok(Scheme::MlxAffine));

        config.quant.global.bits = 6;
        assert_eq!(
            admit_quantization(&config),
            Err(Error::UnsupportedLfm3Quantization)
        );
        config.scheme = Scheme::Fp8Block;
        config.quant.global = Width {
            bits: 8,
            group: 128,
        };
        assert_eq!(admit_quantization(&config), Ok(Scheme::Fp8Block));
        config.scheme = Scheme::ModeloptNvfp4;
        assert_eq!(admit_quantization(&config), Ok(Scheme::ModeloptNvfp4));
        let vl = Config {
            kind: Kind::VisionLanguage,
            quant: Quant {
                global: Width { bits: 4, group: 64 },
                modules: HashMap::new(),
            },
            ..Config::default()
        };
        assert_eq!(
            admit_quantization(&vl),
            Err(Error::UnsupportedLfm3Quantization)
        );

        assert_eq!(scalar(true, &1.0f32.to_le_bytes()), Ok(1.0));
        assert_eq!(
            scalar(false, &1.0f32.to_le_bytes()),
            Err(Error::UnexpectedTensor)
        );
        assert_eq!(scalar(true, &[0, 0, 0]), Err(Error::UnexpectedTensor));

        assert_eq!(embed_projection(Scheme::MlxAffine), ProjKind::Affine);
        assert_eq!(embed_projection(Scheme::Fp8Block), ProjKind::Bf16);
        assert_eq!(embed_projection(Scheme::ModeloptNvfp4), ProjKind::Bf16);
        assert_eq!(
            mixer_projection(Scheme::MlxAffine, true),
            (ProjKind::Affine, None, ProjKind::Affine)
        );
        assert_eq!(
            mixer_projection(Scheme::Fp8Block, true),
            (ProjKind::Fp8, Some(ProjKind::Bf16), ProjKind::Fp8)
        );
        assert_eq!(
            mixer_projection(Scheme::Fp8Block, false),
            (ProjKind::Bf16, None, ProjKind::Bf16)
        );
        assert_eq!(
            mixer_projection(Scheme::ModeloptNvfp4, true),
            (ProjKind::Bf16, None, ProjKind::Bf16)
        );
        assert_eq!(
            ffn_projection(Scheme::MlxAffine),
            (ProjKind::Affine, ProjKind::Affine)
        );
        assert_eq!(
            ffn_projection(Scheme::Fp8Block),
            (ProjKind::Fp8, ProjKind::Fp8)
        );
        assert_eq!(
            ffn_projection(Scheme::ModeloptNvfp4),
            (ProjKind::Nvfp4, ProjKind::Nvfp4)
        );
        assert_eq!(conv_weight_shape(true), [HIDDEN, CONV_TAPS, 1]);
        assert_eq!(conv_weight_shape(false), [HIDDEN, 1, CONV_TAPS]);
        assert_eq!(VOCAB, 128_000);
        let conv = SCHEDULE.iter().filter(|&&t| t == LayerType::Conv).count();
        assert_eq!(conv, 13);
    }
}
