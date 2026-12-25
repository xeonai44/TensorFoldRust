//! ModelOpt's MXFP8 and NVFP4 vision linears decode on the host to bf16,
//! fp32 products rounded once, nearest even.
//!
//! Port of `zig/src/vision/qwen_cuda_dequant.zig` (142 lines).

use tensorfold_core::quant::convert;
use tensorfold_core::quant::nvfp4 as nvfp4_format;

/// The quantized linear formats ModelOpt writes for the vision tower.
///
/// Upstream: `qwen_cuda_dequant.zig:8  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Mxfp8,
    Nvfp4,
}

/// Inputs sharing one scale: an e8m0 power of two (MXFP8) or an e4m3 value
/// (NVFP4).
///
/// Upstream: `qwen_cuda_dequant.zig:11  pub fn group`.
pub fn group(kind: Kind) -> usize {
    match kind {
        Kind::Mxfp8 => 32,
        Kind::Nvfp4 => nvfp4_format::GROUP,
    }
}

/// Every e4m3fn code as fp32; 0x7f and 0xff are NaN, as torch's
/// float8_e4m3fn reads them.
fn e4m3_values() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    for (b, v) in t.iter_mut().enumerate() {
        let exp = ((b >> 3) & 0xF) as i32;
        let man = (b & 7) as f32;
        let mag = if b & 0x7f == 0x7f {
            f32::NAN
        } else if exp == 0 {
            man * 2f32.powi(-9)
        } else {
            (8.0 + man) * 2f32.powi(exp - 10)
        };
        *v = if b & 0x80 != 0 { -mag } else { mag };
    }
    t
}

/// Every e8m0 byte as the fp32 power of two 2^(e - 127); 255 is NaN.
fn e8m0_values() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    for (e, v) in t.iter_mut().enumerate() {
        *v = if e == 255 {
            f32::NAN
        } else {
            2f32.powi(e as i32 - 127)
        };
    }
    t
}

/// bf16 [n, k] of an NVFP4 linear: e2m1 code * e4m3 scale per 16 inputs *
/// `global`, low nibble first, as fp32.
///
/// Upstream: `qwen_cuda_dequant.zig:35  pub fn nvfp4`.
///
/// # Panics
/// When the slices are shorter than `n` rows of `k` codes/scales.
pub fn nvfp4(out: &mut [u16], codes: &[u8], scales: &[u8], global: f32, n: usize, k: usize) {
    let grid = [
        0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let e4m3 = e4m3_values();
    let groups = k / 16;
    for r in 0..n {
        for g in 0..groups {
            let scale = e4m3[scales[r * groups + g] as usize];
            let bytes = &codes[r * (k / 2) + g * 8..][..8];
            let dst = &mut out[r * k + g * 16..][..16];
            for (j, byte) in bytes.iter().enumerate() {
                dst[2 * j] = convert::bf16(grid[(byte & 0xF) as usize] * scale * global);
                dst[2 * j + 1] = convert::bf16(grid[(byte >> 4) as usize] * scale * global);
            }
        }
    }
}

/// bf16 [n, k] of an MXFP8 linear: e4m3 code * 2^(e8m0 - 127) per 32 inputs,
/// as fp32.
///
/// Upstream: `qwen_cuda_dequant.zig:53  pub fn mxfp8`.
///
/// # Panics
/// When the slices are shorter than `n` rows of `k` codes/scales.
pub fn mxfp8(out: &mut [u16], codes: &[u8], scales: &[u8], n: usize, k: usize) {
    let e4m3 = e4m3_values();
    let powers = e8m0_values();
    let groups = k / 32;
    for r in 0..n {
        for g in 0..groups {
            let scale = powers[scales[r * groups + g] as usize];
            let src = &codes[r * k + g * 32..][..32];
            let dst = &mut out[r * k + g * 32..][..32];
            for (code, v) in src.iter().zip(dst.iter_mut()) {
                *v = convert::bf16(e4m3[*code as usize] * scale);
            }
        }
    }
}

#[cfg(test)]
fn bf16_value(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::quant::fp8;

    /// Upstream: `qwen_cuda_dequant.zig:75  test "Qwen tower weights: every e4m3 and e8m0 byte decodes as core's references"`.
    #[test]
    fn every_e4m3_and_e8m0_byte_decodes_as_cores_references() {
        let e4m3 = e4m3_values();
        let powers = e8m0_values();
        for b in 0..256usize {
            let want = fp8::e4m3(b as u8);
            if want.is_nan() {
                assert!(e4m3[b].is_nan());
            } else {
                assert_eq!(want as f32, e4m3[b]);
            }
            if b == 255 {
                assert!(powers[b].is_nan());
            } else {
                assert_eq!(2f64.powi(b as i32 - 127), powers[b] as f64);
            }
        }
        assert_eq!(0x0040_0000u32, powers[0].to_bits()); // 2^-127, an fp32 subnormal
    }

    /// Upstream: `qwen_cuda_dequant.zig:91  test "Qwen tower weights: NVFP4 against hand-decoded values"`.
    #[test]
    fn nvfp4_against_hand_decoded_values() {
        // one row of 32: bytes 0 and 8 open the two scale groups; 0xF2 holds code 2 (1.0) low and code 15 (-6) high
        let mut codes = [0u8; 16];
        codes[0] = 0xF2;
        codes[1] = 0x97; // code 7 (6), code 9 (-0.5)
        codes[8] = 0x35; // column 16: code 5 (3), column 17: code 3 (1.5)
        codes[15] = 0x80; // column 30: code 0, column 31: code 8 (negative zero)
        let scales = [0x38u8, 0x40]; // 1.0 and 2.0
        let mut out = [0u16; 32];
        nvfp4(&mut out, &codes, &scales, 0.25, 1, 32);
        let want = [
            (0usize, 0.25f32),
            (1, -1.5),
            (2, 1.5),
            (3, -0.125),
            (16, 1.5),
            (17, 0.75),
            (5, 0.0),
        ];
        for (at, value) in want {
            assert_eq!(value, bf16_value(out[at]));
        }
        assert_eq!(0x0000, out[30]);
        assert_eq!(0x8000, out[31]); // -0 stays -0
        // a global scale that is no power of two: the fp32 product rounds to bf16 once, nearest even
        nvfp4(&mut out[0..16], &codes[0..8], &scales[0..1], 0.0123, 1, 16);
        assert_eq!(convert::bf16(1.0 * 1.0 * 0.0123), out[0]);
        assert_eq!(convert::bf16(-6.0 * 1.0 * 0.0123), out[1]);
    }

    /// Upstream: `qwen_cuda_dequant.zig:120  test "Qwen tower weights: NVFP4 NaN scales stay NaN and a zero scale zeroes its group"`.
    #[test]
    fn nvfp4_nan_scales_stay_nan_and_a_zero_scale_zeroes_its_group() {
        let codes = [0x22u8; 16];
        let scales = [0x7fu8, 0x00];
        let mut out = [0u16; 32];
        nvfp4(&mut out, &codes, &scales, 1.0, 1, 32);
        for v in &out[0..16] {
            assert!(bf16_value(*v).is_nan());
        }
        for v in &out[16..] {
            assert_eq!(0.0f32, bf16_value(*v));
        }
    }

    /// Upstream: `qwen_cuda_dequant.zig:130  test "Qwen tower weights: MXFP8 against hand-decoded values"`.
    #[test]
    fn mxfp8_against_hand_decoded_values() {
        // two rows of 32: e4m3 0x38 is 1.0, 0xC0 is -2, 0x7E is 448, 0x01 is 2^-9
        let mut codes = [0x38u8; 64];
        codes[1] = 0xC0;
        codes[2] = 0x7E;
        codes[3] = 0x01;
        codes[32] = 0x00;
        let scales = [127 + 3, 127 - 2]; // 8 and 0.25
        let mut out = [0u16; 64];
        mxfp8(&mut out, &codes, &scales, 2, 32);
        assert_eq!(8.0f32, bf16_value(out[0]));
        assert_eq!(-16.0f32, bf16_value(out[1]));
        assert_eq!(3584.0f32, bf16_value(out[2]));
        assert_eq!(0.015625f32, bf16_value(out[3]));
        assert_eq!(0.0f32, bf16_value(out[32]));
        assert_eq!(0.25f32, bf16_value(out[33]));
        // e8m0 255 is NaN and 0 is 2^-127 (the bf16 subnormal 0x0040 for 1.0)
        mxfp8(&mut out, &codes, &[255, 0], 2, 32);
        assert!(bf16_value(out[0]).is_nan());
        assert_eq!(0x0040, out[33]);
    }
}
