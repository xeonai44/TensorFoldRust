//! Vision launch formulas and an independent scalar M-RoPE reference for the
//! device contract.
//!
//! Port of `zig/src/families/flashnext/vision_contract.zig:1-176`'s host
//! math: the symbol/name tables, the axis rule, the accumulation/order
//! reference and the M-RoPE scalar reference with its inline test. The
//! compiled pipeline `spec` descriptors (`vision_contract.zig:65-76`) stay
//! with the Metal source compiler in `sources.rs`.

use crate::grammar;
use crate::rotary_config;
use crate::window_config;

fn from_bf16(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    ((bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1)) >> 16) as u16
}

/// The kernel source selector (vision_contract.zig:14 Which).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    Mask,
    Mrope,
    Target,
    Mtp,
    Pooled,
    Absolute,
    Positioned,
}

/// The stored rotary table's word count (vision_contract.zig:15).
pub const TABLE_WORDS: usize = rotary_config::WORDS;
/// The widest window (vision_contract.zig:16).
pub const MAXIMUM: usize = window_config::MAXIMUM;
pub const PACKED_WIDTH: usize = 13_952;
pub const OUTPUT_WIDTH: usize = 24 * 256 + 2 * 256 + 4 * 128;

const PREP_SYMBOL: &str = "custom_kernel_q4_attn_prep_63a42a6cd8e0434a_bfloat16_t_int32_t_float_float_float_floatc_floatc_bfloat16_t_bfloat16_t_bfloat16_t";
const POOL_SYMBOL: &str = "custom_kernel_q4_idx_pool_6d826f5ebecec197_bfloat16_t_int32_tc_float_floatc_floatc_bfloat16_t";

/// Upstream: `vision_contract.zig:24  pub fn isPool`.
#[must_use]
pub fn is_pool(w: Which) -> bool {
    matches!(w, Which::Pooled | Which::Absolute | Which::Positioned)
}

/// Upstream: `vision_contract.zig:27  pub fn symbol`.
#[must_use]
pub fn symbol(w: Which) -> &'static str {
    match w {
        Which::Mask => "fz_mask_rows",
        Which::Mrope => "fn_attn_prep_mrope",
        Which::Target | Which::Mtp => PREP_SYMBOL,
        Which::Pooled => POOL_SYMBOL,
        Which::Absolute => "fz_idx_pool_abs",
        Which::Positioned => "fz_idx_pool_pos",
    }
}

fn recorded(file: &str) -> &'static str {
    crate::generated_sources::SOURCES
        .iter()
        .find(|s| s.name == file)
        .map_or("", |s| s.text)
}

/// Upstream: `vision_contract.zig:41  pub fn source`.
#[must_use]
pub fn source(w: Which) -> &'static str {
    match w {
        Which::Mask => grammar::SOURCE,
        Which::Mrope => include_str!("../../../kernels/metal/prefill/fn_mrope.metal"),
        Which::Target | Which::Mtp => recorded("q4_attn_prep_63a42a6cd8e0434a.metal"),
        Which::Pooled => recorded("q4_idx_pool_6d826f5ebecec197.metal"),
        Which::Absolute => include_str!("../../../kernels/metal/prefill/fn_select.metal"),
        Which::Positioned => include_str!("../../../kernels/metal/prefill/fn_pool_pos.metal"),
    }
}

/// Upstream: `vision_contract.zig:51  pub fn name`.
#[must_use]
pub fn name(w: Which, scaled: bool) -> &'static str {
    match w {
        Which::Mask => "flashnext vision fz_mask_rows",
        Which::Mrope => {
            if scaled {
                "flashnext vision fn_attn_prep_mrope YaRN x4"
            } else {
                "flashnext vision fn_attn_prep_mrope"
            }
        }
        Which::Target => {
            if scaled {
                "flashnext rotary target YaRN x4"
            } else {
                "flashnext rotary target"
            }
        }
        Which::Mtp => {
            if scaled {
                "flashnext rotary mtp YaRN x4"
            } else {
                "flashnext rotary mtp"
            }
        }
        Which::Pooled => {
            if scaled {
                "flashnext rotary pooled YaRN x4"
            } else {
                "flashnext rotary pooled"
            }
        }
        Which::Absolute => {
            if scaled {
                "flashnext rotary absolute YaRN x4"
            } else {
                "flashnext rotary absolute"
            }
        }
        Which::Positioned => {
            if scaled {
                "flashnext rotary positioned YaRN x4"
            } else {
                "flashnext rotary positioned"
            }
        }
    }
}

/// The rotary table for `log2base` over the window's trained length
/// (vision_contract.zig:62 table).
#[must_use]
pub fn table(log2base: f32, factor: f64) -> [f32; TABLE_WORDS] {
    rotary_config::table(log2base, factor, window_config::TRAINED)
}

/// The M-RoPE axis a rotary frequency index reads: text 0, with the image's
/// height and width axes at their section positions (vision_contract.zig:77
/// axis).
#[must_use]
pub fn axis(i: usize) -> usize {
    if i % 3 == 1 && i < 33 {
        1
    } else if i % 3 == 2 && i < 30 {
        2
    } else {
        0
    }
}

/// How a sum's terms round (vision_contract.zig:81 Accum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accum {
    F64,
    F32,
    F16,
    Bf16,
}

/// The order terms are summed in (vision_contract.zig:82 Order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Sequential,
    Pairwise,
    Strided,
}

fn to_f16(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x7f_ffff;
    if v.is_nan() {
        return f32::from_bits((sign | 0x7e00) << 16);
    }
    let half: u32 = if exp > 15 {
        sign | 0x7c00
    } else if exp < -14 {
        let shift = -14 - exp;
        if shift > 24 {
            sign
        } else {
            let m = 0x80_0000 | mant;
            let mut q = m >> (shift + 13);
            let rem = m & ((1u32 << (shift + 13)) - 1);
            let tie = 1u32 << (shift + 12);
            if rem > tie || (rem == tie && q & 1 == 1) {
                q += 1;
            }
            sign | q
        }
    } else {
        let mut q = ((exp + 15) as u32) << 10 | (mant >> 13);
        let rem = mant & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && q & 1 == 1) {
            q += 1;
        }
        sign | q
    };
    let h = half as u16;
    let sign = u32::from(h & 0x8000) << 16;
    let e = u32::from((h >> 10) & 0x1f);
    let m = u32::from(h & 0x3ff);
    if e == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (m << 13))
    } else if e == 0 {
        f32::from_bits(sign | (m << 13)) * 2f32.powi(-14)
    } else {
        f32::from_bits(sign | ((e + 127 - 15) << 23) | (m << 13))
    }
}

/// Upstream: `vision_contract.zig:83  pub fn round`.
#[must_use]
pub fn round(v: f64, acc: Accum) -> f64 {
    match acc {
        Accum::F64 => v,
        Accum::F32 => f64::from(v as f32),
        Accum::F16 => f64::from(to_f16(v as f32)),
        Accum::Bf16 => f64::from(from_bf16(to_bf16(v as f32))),
    }
}

fn sum(terms: &[f64], acc: Accum, order: Order) -> f64 {
    let mut tmp = [0f64; 256];
    if order == Order::Pairwise {
        tmp[..terms.len()].copy_from_slice(terms);
        let mut n = terms.len();
        while n > 1 {
            for i in 0..n / 2 {
                tmp[i] = round(tmp[i * 2] + tmp[i * 2 + 1], acc);
            }
            n /= 2;
        }
        return tmp[0];
    }
    if order == Order::Strided {
        tmp[..32].fill(0.0);
        for (i, &v) in terms.iter().enumerate() {
            tmp[i % 32] = round(tmp[i % 32] + v, acc);
        }
        return sum(&tmp[..32], acc, Order::Pairwise);
    }
    let mut result = 0.0f64;
    for &v in terms {
        result = round(result + v, acc);
    }
    result
}

/// Upstream: `vision_contract.zig:112  pub fn reference`.
pub fn reference(
    p: &[u16],
    pos: [i32; 3],
    weights: [&[f32]; 3],
    eps: f32,
    log2base: f32,
    out: &mut [u16],
) {
    reference_with(
        p,
        pos,
        weights,
        eps,
        log2base,
        Accum::F64,
        Order::Sequential,
        out,
        None,
    );
}

/// Upstream: `vision_contract.zig:116  pub fn referenceWith`.
#[allow(clippy::too_many_arguments)]
pub fn reference_with(
    p: &[u16],
    pos: [i32; 3],
    weights: [&[f32]; 3],
    eps: f32,
    log2base: f32,
    acc: Accum,
    order: Order,
    out: &mut [u16],
    magnitude: Option<&mut [f64]>,
) {
    let rotary = table(log2base, 0.0);
    reference_table_with(p, pos, weights, eps, &rotary, acc, order, out, magnitude);
}

/// Upstream: `vision_contract.zig:121  pub fn normalizedRotation`.
#[allow(clippy::too_many_arguments)]
pub fn normalized_rotation(
    input: &[u16],
    pos: [i32; 3],
    weights: &[f32],
    eps: f32,
    rotary: &[f32; TABLE_WORDS],
    acc: Accum,
    order: Order,
    out: &mut [u16],
    mut magnitude: Option<&mut [f64]>,
) {
    let width = input.len();
    assert!((width == 128 || width == 256) && rotary.len() == TABLE_WORDS);
    let mut terms = [0f64; 256];
    for (h, term) in input.iter().zip(terms.iter_mut()) {
        let x = f64::from(from_bf16(*h));
        *term = x * x;
    }
    let inv = 1.0
        / (sum(&terms[..width], acc, order) / width as f64 + f64::from(eps)).sqrt();
    let mut normed = [0f64; 256];
    for d in 0..width {
        normed[d] = f64::from(from_bf16(to_bf16(
            (f64::from(from_bf16(input[d])) * inv * f64::from(weights[d])) as f32,
        )));
    }
    for d in 0..width {
        let mut x = normed[d];
        let mut mag = x.abs();
        if d < 64 {
            let i = d % 32;
            let freq: f64 = if rotary[1] != 0.0 {
                f64::from(rotary[3 + i])
            } else {
                (-(i as f64 / 32.0) * f64::from(rotary[0])).exp2()
            };
            let angle = f64::from(pos[axis(i)]) * freq;
            let scale: f64 = if rotary[1] != 0.0 {
                f64::from(rotary[2])
            } else {
                1.0
            };
            let co = angle.cos() * scale;
            let si = angle.sin() * scale;
            mag = (if d < 32 {
                (normed[d] * co).abs() + (normed[d + 32] * si).abs()
            } else {
                (normed[d - 32] * si).abs() + (normed[d] * co).abs()
            }) * (1.0 + angle.abs());
            x = if d < 32 {
                normed[d] * co - normed[d + 32] * si
            } else {
                normed[d - 32] * si + normed[d] * co
            };
        }
        out[d] = to_bf16(x as f32);
        if let Some(m) = magnitude.as_deref_mut() {
            m[d] = mag;
        }
    }
}

/// Upstream: `vision_contract.zig:150  pub fn referenceTableWith`.
#[allow(clippy::too_many_arguments)]
pub fn reference_table_with(
    p: &[u16],
    pos: [i32; 3],
    weights: [&[f32]; 3],
    eps: f32,
    rotary: &[f32; TABLE_WORDS],
    acc: Accum,
    order: Order,
    out: &mut [u16],
    mut magnitude: Option<&mut [f64]>,
) {
    for head in 0..30 {
        let kind: usize = if head < 24 {
            0
        } else if head < 26 {
            1
        } else {
            2
        };
        let width: usize = if kind == 2 { 128 } else { 256 };
        let src: usize = if kind == 0 {
            head * 512
        } else if kind == 1 {
            24 * 512 + (head - 24) * 256
        } else {
            24 * 512 + 4 * 256 + (head - 26) * 128
        };
        let dst: usize = if kind == 0 {
            head * 256
        } else if kind == 1 {
            24 * 256 + (head - 24) * 256
        } else {
            26 * 256 + (head - 26) * 128
        };
        normalized_rotation(
            &p[src..src + width],
            pos,
            weights[kind],
            eps,
            rotary,
            acc,
            order,
            &mut out[dst..dst + width],
            magnitude.as_deref_mut().map(|m| &mut m[dst..dst + width]),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors vision_contract.zig:160.
    #[test]
    fn flash_next_contracts_m_rope_scalar_reference_keeps_text_axes_and_distinguishes_image_axes() {
        let p = [0x3f80u16; PACKED_WIDTH];
        let w = [1f32; 256];
        let mut text = [0u16; OUTPUT_WIDTH];
        let mut image = [0u16; OUTPUT_WIDTH];
        reference(&p, [0, 0, 0], [&w, &w, &w[..128]], 0.0, 0.0, &mut text);
        for h in text {
            assert_eq!(0x3f80, h);
        }
        reference(&p, [3, 5, 7], [&w, &w, &w[..128]], 0.0, 0.0, &mut image);
        assert_eq!(&[0xbf91, 0x3f9f, 0x3dc6], &image[..3]);
        assert_eq!(&[0xbf59, 0xbf2d, 0x3fb5], &image[32..35]);
        assert_eq!(0, axis(30));
        assert_eq!(1, axis(31));
        for head in 0..30 {
            let start: usize = if head < 26 {
                head * 256
            } else {
                26 * 256 + (head - 26) * 128
            };
            assert_eq!(&image[..64], &image[start..start + 64]);
        }
    }
}
