//! Exact BiasCorr zero-input and fused-SwiGLU production-oracle checks for
//! the XPU FP64 probe.
//!
//! Port of `zig/src/xpu/fp64_bias_audit.zig` (162 lines). The GPU zero-input
//! and fused-SwiGLU walks need the XPU runtime and stay unported; the pure
//! audit tags, logical widths and SwiGLU bound parser are ported.

use crate::qwen27_config;

/// Upstream: `fp64_bias_audit.zig:21  fn auditTagsEnabled`.
pub fn audit_tags_enabled() -> bool {
    std::env::var("XPU_BIASCORR_TAG_AUDIT")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Upstream: `fp64_bias_audit.zig:26  fn auditFp16Value`.
pub fn audit_fp16_value(bits: u16) -> f32 {
    let sign = (bits >> 15) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // subnormal: normalize
            let mut m = frac;
            let mut e: i32 = -14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | ((e + 127) as u32) << 23 | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

/// Upstream: `fp64_bias_audit.zig:31  fn auditLogicalWidth`.
pub fn audit_logical_width(layer: usize, site: u32) -> usize {
    match site {
        0 => {
            if qwen27_config::is_attention(layer) {
                14336
            } else {
                16480
            }
        }
        2 => 34816,
        1 | 3 => 5120,
        _ => 0,
    }
}

/// Deterministic exact-FP16 tags for the unique-index audit sidecar, in
/// device column order.
///
/// Upstream: `fp64_bias_audit.zig:41  fn auditExpected`.
pub fn audit_expected(layer: usize, site: u32, c: usize) -> f32 {
    if c >= audit_logical_width(layer, site) {
        return 0.0;
    }
    let bits: u16 = if site == 2 {
        let lane = c % 32;
        let block = c / 32;
        let ch = block * 16 + (lane % 16);
        let mut b = (ch + 1) as u16;
        if lane >= 16 {
            b |= 0x8000;
        }
        b
    } else {
        (c + 1) as u16
    };
    audit_fp16_value(bits)
}

/// Upstream: `fp64_bias_audit.zig:101  fn swigluMaxRelL2`.
pub fn swiglu_max_rel_l2_with(v: Option<&str>) -> Result<f64, SwigluRelL2Bound> {
    let Some(text) = v else {
        return Ok(5.0e-3);
    };
    let bound: f64 = text.parse().map_err(|_| SwigluRelL2Bound)?;
    if !bound.is_finite() || bound <= 0.0 {
        return Err(SwigluRelL2Bound);
    }
    Ok(bound)
}

/// Upstream: `fp64_bias_audit.zig:101`'s error name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwigluRelL2Bound;

impl std::fmt::Display for SwigluRelL2Bound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadSwigluRelL2Bound")
    }
}

impl std::error::Error for SwigluRelL2Bound {}

/// Upstream: `fp64_bias_audit.zig:101  fn swigluMaxRelL2`.
pub fn swiglu_max_rel_l2() -> Result<f64, SwigluRelL2Bound> {
    let v = std::env::var("XPU_FP64_SWIGLU_MAX_REL_L2").ok();
    swiglu_max_rel_l2_with(v.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: exact fp16 conversion, logical widths, tag interleaving
    /// and the SwiGLU bound parser pin upstream's audit helpers.
    #[test]
    fn audit_fp16_values_logical_widths_tags_and_the_swiglu_bound_are_exact() {
        assert_eq!(audit_fp16_value(0x3c00), 1.0);
        assert_eq!(audit_fp16_value(0x8000).to_bits(), (-0.0f32).to_bits());
        assert!(audit_fp16_value(0x7c00).is_infinite());
        assert_eq!(audit_logical_width(0, 0), 16480);
        assert_eq!(audit_logical_width(3, 0), 14336);
        assert_eq!(audit_logical_width(0, 2), 34816);
        assert_eq!(audit_logical_width(0, 1), 5120);
        assert_eq!(audit_logical_width(0, 4), 0);
        assert_eq!(audit_expected(0, 1, 0), audit_fp16_value(1));
        assert_eq!(audit_expected(0, 2, 16), audit_fp16_value(0x8001));
        assert_eq!(audit_expected(0, 1, 5120), 0.0);
        assert_eq!(swiglu_max_rel_l2_with(None), Ok(5.0e-3));
        assert_eq!(swiglu_max_rel_l2_with(Some("0.1")), Ok(0.1));
        assert_eq!(
            swiglu_max_rel_l2_with(Some("0")),
            Err(SwigluRelL2Bound)
        );
        assert_eq!(
            swiglu_max_rel_l2_with(Some("nan")),
            Err(SwigluRelL2Bound)
        );
    }
}
