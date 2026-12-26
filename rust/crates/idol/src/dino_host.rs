//! The host's part of an Idol DINOv3 encode: the RoPE tables and the
//! normalized patches, rounded as torch rounds them.
//!
//! Port of `zig/src/families/idol/dino_host.zig` (101 lines).

use crate::dino_config as cfg;

/// fp32 to bf16 bits, ties to even, as torch's `.to(bfloat16)` rounds (NaN
/// stays NaN).
///
/// Upstream: `dino_host.zig:6  pub fn bits`.
#[must_use]
pub fn bits(v: f32) -> u16 {
    let u = v.to_bits();
    if v.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    (u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1) >> 16) as u16
}

/// The fp32 value of bf16 bits.
///
/// Upstream: `dino_host.zig:13  pub fn value`.
#[must_use]
pub fn value(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// ImageEncoder's ImageNet mean and std, fp32 as `torch.tensor` makes them.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// transformers' inv_freq: 1 / 100 ** arange(0, 1, 4 / 64) in fp32 (generated,
/// not the checkpoint's bf16 periods).
///
/// Upstream: `dino_host.zig:22  pub fn invFreq`.
#[must_use]
pub fn inv_freq() -> [f32; cfg::ROPE_FREQS] {
    let mut out = [0.0f32; cfg::ROPE_FREQS];
    for (i, o) in out.iter_mut().enumerate() {
        let e = i as f64 * 4.0 / cfg::HEAD_DIM as f64;
        let p = cfg::ROPE_THETA.powf(e) as f32;
        *o = 1.0 / p;
    }
    out
}

/// cos and sin [4096, 64] bf16 bits for the patches: angles 2 pi y f, 2 pi x f
/// (fp32, as torch's ops run), tiled twice.
///
/// Upstream: `dino_host.zig:33  pub fn rope`.
pub fn rope(cos: &mut [u16], sin: &mut [u16]) {
    assert!(cos.len() == cfg::PATCHES * cfg::HEAD_DIM && sin.len() == cos.len());
    let inv = inv_freq();
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    for h in 0..cfg::GRID {
        for w in 0..cfg::GRID {
            let p = h * cfg::GRID + w;
            // patch centers in [-1, 1]: 2 ((i + 0.5) / 64) - 1, exact in fp32
            let at = [
                2.0 * ((h as f32 + 0.5) / cfg::GRID as f32) - 1.0,
                2.0 * ((w as f32 + 0.5) / cfg::GRID as f32) - 1.0,
            ];
            for j in 0..cfg::HEAD_DIM {
                let axis = (j % 32) / cfg::ROPE_FREQS;
                let a = (two_pi * at[axis]) * inv[j % cfg::ROPE_FREQS];
                let x = f64::from(a);
                cos[p * cfg::HEAD_DIM + j] = bits(x.cos() as f32);
                sin[p * cfg::HEAD_DIM + j] = bits(x.sin() as f32);
            }
        }
    }
}

/// The patch embedding's input [4096, 768] bf16 bits from pixels
/// [3, 1024, 1024] in [0, 1]: `(x - mean) / std` in fp32.
///
/// Upstream: `dino_host.zig:52  pub fn patchRows`.
pub fn patch_rows(pixels: &[f32], out: &mut [u16]) {
    assert!(pixels.len() == 3 * cfg::IMAGE * cfg::IMAGE);
    assert!(out.len() == cfg::PATCHES * cfg::PATCH_K);
    let p = cfg::PATCH;
    for ph in 0..cfg::GRID {
        for pw in 0..cfg::GRID {
            let row = &mut out[(ph * cfg::GRID + pw) * cfg::PATCH_K..][..cfg::PATCH_K];
            for c in 0..3 {
                for kh in 0..p {
                    let src = &pixels[(c * cfg::IMAGE + ph * p + kh) * cfg::IMAGE + pw * p..][..p];
                    for (kw, &v) in src.iter().enumerate() {
                        row[(c * p + kh) * p + kw] = bits((v - MEAN[c]) / STD[c]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The next f32 toward +inf, used by the upstream-style relative check.
    fn approx_rel(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol * b.abs()
    }

    /// Mirrors dino_host.zig:64: the RoPE tables: the first patch's angles, the
    /// axes' halves and the tiling.
    #[test]
    fn the_rope_tables_the_first_patchs_angles_the_axess_halves_and_the_tiling() {
        let mut cos = vec![0u16; cfg::PATCHES * cfg::HEAD_DIM];
        let mut sin = vec![0u16; cfg::PATCHES * cfg::HEAD_DIM];
        rope(&mut cos, &mut sin);
        let inv = inv_freq();
        assert_eq!(1.0f32, inv[0]);
        assert!(approx_rel(inv[15], 1.0 / 74.989_42, 1e-6));
        // patch (0, 0) sits at (-63/64, -63/64): its y and x halves agree, and
        // the second 32 repeat the first
        let two_pi = (2.0 * std::f64::consts::PI) as f32;
        let a = two_pi * (-63.0f32 / 64.0) * inv[0];
        let y0 = f64::from(a).cos() as f32;
        assert_eq!(bits(y0), cos[0]);
        for j in 0..32 {
            assert_eq!(cos[j], cos[32 + j]);
        }
        for j in 0..16 {
            assert_eq!(sin[j], sin[16 + j]);
        }
        // patch (0, 1): x moves, y does not
        assert_eq!(cos[0], cos[cfg::HEAD_DIM]);
        assert!(cos[16] != cos[cfg::HEAD_DIM + 16]);
    }

    /// Mirrors dino_host.zig:84: bf16 rounding is to nearest, ties to even.
    #[test]
    fn bf16_rounding_is_to_nearest_ties_to_even() {
        assert_eq!(0x3f80u16, bits(1.0 + 1.0 / 256.0));
        assert_eq!(0x3f82u16, bits(1.0 + 3.0 / 256.0));
        assert_eq!(-2.5f32, value(bits(-2.5)));
    }

    /// Mirrors dino_host.zig:90: a patch row takes its 16 x 16 pixels channel
    /// by channel, normalized.
    #[test]
    fn a_patch_row_takes_its_16_x_16_pixels_channel_by_channel_normalized() {
        let mut px = vec![0.0f32; 3 * cfg::IMAGE * cfg::IMAGE];
        for (i, v) in px.iter_mut().enumerate() {
            *v = (i % 251) as f32 / 255.0;
        }
        let mut out = vec![0u16; cfg::PATCHES * cfg::PATCH_K];
        patch_rows(&px, &mut out);
        // patch (2, 5), channel 1, row 3, column 7
        let src = px[(cfg::IMAGE + 2 * 16 + 3) * cfg::IMAGE + 5 * 16 + 7];
        assert_eq!(
            bits((src - 0.456) / 0.224),
            out[(2 * cfg::GRID + 5) * cfg::PATCH_K + (16 + 3) * 16 + 7]
        );
    }
}
