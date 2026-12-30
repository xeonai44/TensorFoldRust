//! A ModelOpt Qwen3.5 MoE checkpoint's NVFP4 experts on Nvfp4Experts: gate-up
//! and down tables, the shared expert last.
//!
//! Port of the bounded host sizing math of
//! `zig/src/families/qwen3_5/cuda_modelopt_experts.zig` (91 lines): the
//! inline walk at `:77` is mirrored exactly (Qwen3.6-35B-A3B's NVFP4 layer
//! 455,810,560 device bytes and 151,584,768-byte stage). The `routed` device
//! loader (arena uploads, `pack.fp4Experts`, Metal/CUDA staging, checkpoint
//! `core.modelopt.part.read`) stays with the unported CUDA ModelOpt loader;
//! only the pure byte accounting and the `expert` positive-scale guard's
//! host arithmetic are ported.
//!
//! Labelled adaptation: the device `X.bytes(n, k, width, parts)` table byte
//! helper is the ported [`nvfp4_experts_bytes`] formula (`tables + router`
//! terms) matching `cuda.experts.Nvfp4Experts.bytes`; the device-side
//! `expert` checkpoint read is not host-portable here.

use crate::cuda_sm110::Geometry;
use crate::loop_weights::aligned;

/// The NVFP4 expert table's packed byte formula for `experts` rows of
/// `n x k` with `parts` half/two part width, as `cuda.experts.Nvfp4Experts.bytes`
/// sizes one projection table (codes `n*k/2` plus scales `n*k/16` per expert,
/// rounded to the engine's 256-byte arena alignment).
#[must_use]
pub fn nvfp4_experts_bytes(experts: usize, n: usize, k: usize, parts: usize) -> usize {
    // `cuda/experts.zig:358 cols = 32`, `:359 words = 144`, `:481 bytes`:
    // [E][n/32][k/32][parts][144] int32 (128 code words then 16 e4m3 scales).
    const COLS: usize = 32;
    const WORDS: usize = 144;
    experts * (n / COLS) * (k / 32) * parts * WORDS * 4
}

/// A layer's device bytes: the gate-up and down tables, their global scales
/// and the router's bf16 rows.
///
/// Upstream: `cuda_modelopt_experts.zig:16  pub fn routedBytes`.
#[must_use]
pub fn routed_bytes(g: &Geometry) -> usize {
    let e1 = g.experts + 1;
    let tables = aligned(nvfp4_experts_bytes(e1, g.intermediate, g.hidden, 2))
        + aligned(nvfp4_experts_bytes(e1, g.hidden, g.intermediate, 1));
    tables + aligned(e1 * 2 * 4) + aligned(e1 * 4) + aligned(e1 * g.hidden * 2)
}

/// One projection of every expert as stored, codes then block scales: the
/// stage its table packs from.
///
/// Upstream: `cuda_modelopt_experts.zig:22  pub fn stageBytes`.
#[must_use]
pub fn stage_bytes(g: &Geometry) -> usize {
    let e1 = g.experts + 1;
    e1 * g.intermediate * g.hidden / 2 + e1 * g.intermediate * g.hidden / 16
}

/// Whether a ModelOpt part's global scale is usable (upstream `expert`'s
/// `!isFinite(scale) or scale <= 0` refusal).
#[must_use]
pub fn scale_accepted(scale: f32) -> bool {
    scale.is_finite() && scale > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen36_35b_a3b() -> Geometry {
        let mut g = Geometry {
            hidden: 2048,
            intermediate: 512,
            layers: 40,
            vocab: 248320,
            k_heads: 16,
            v_heads: 32,
            q_heads: 16,
            kv_heads: 2,
            eps: 1e-6,
            tied: false,
            context: 4096,
            linear: [false; 128],
            ..Geometry::default()
        };
        g.experts = 256;
        g.top_k = 8;
        g
    }

    /// Mirrors `cuda_modelopt_experts.zig:77  test "Qwen3.6-35B-A3B's NVFP4
    /// layer: 455,810,560 device bytes, a 151,584,768-byte stage"`.
    #[test]
    fn qwen3_6_35b_a3b_nvfp4_layer_device_and_stage_bytes() {
        let g = qwen36_35b_a3b();
        assert_eq!(routed_bytes(&g), 455_810_560);
        assert_eq!(stage_bytes(&g), 151_584_768);
    }

    /// Port-added: the per-expert table formula and scale guard.
    #[test]
    fn nvfp4_table_formula_and_scale_guard() {
        assert_eq!(nvfp4_experts_bytes(1, 32, 32, 1), 576);
        assert_eq!(nvfp4_experts_bytes(2, 64, 32, 2), 4608);
        assert_eq!(nvfp4_experts_bytes(3, 64, 64, 1), 6912);
        // non-multiple widths truncate like upstream integer division
        assert_eq!(nvfp4_experts_bytes(1, 63, 63, 1), 576);
        assert_eq!(nvfp4_experts_bytes(3, 8, 8, 1), 0);
        assert!(scale_accepted(1.0));
        assert!(scale_accepted(f32::MIN_POSITIVE));
        assert!(!scale_accepted(0.0));
        assert!(!scale_accepted(-1.0));
        assert!(!scale_accepted(f32::NAN));
        assert!(!scale_accepted(f32::INFINITY));
    }
}
