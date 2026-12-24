//! Rows as NVFP4 (e2m1 codes, an e4m3 scale per 16, an optional fp32 global
//! scale), quantized on the host.
//!
//! Port of `zig/src/core/nvfp4_store.zig` (153 lines). The port drops the
//! allocator and slice-out parameters' aliasing: quantization writes into
//! caller slices (`&mut [u8]`, `&mut [f64]`), and a NaN refusal is the
//! explicit [`Error::NaN`].

use crate::exlr8_codec::e4m3_from_f32;
use crate::quant::fp8;
use crate::quant::nvfp4;

/// Inputs one e4m3 scale covers (upstream nvfp4_store.zig:7 group).
pub const GROUP: usize = nvfp4::GROUP;

/// e2m1's largest magnitude (upstream nvfp4_store.zig:8 max_code).
pub const MAX_CODE: f64 = 6.0;

/// e4m3's largest scale: a value past `6 * MAX_SCALE * global` saturates
/// there, infinities included (upstream nvfp4_store.zig:28 max_scale).
pub const MAX_SCALE: f64 = 448.0;

/// The e2m1 code nearest `x` (ties to the even code), saturating at ±6
/// (upstream nvfp4_store.zig:11 e2m1Code).
pub fn e2m1_code(x: f64) -> u8 {
    const MAGS: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let a = x.abs();
    if a >= MAX_CODE {
        // Infinities too.
        return 7 | if x < 0.0 { 8 } else { 0 };
    }
    let mut best: u8 = 0;
    for (i, &m) in MAGS.iter().enumerate() {
        let d = (a - m).abs();
        let bd = (a - MAGS[best as usize]).abs();
        if d < bd || (d == bd && i % 2 == 0 && best % 2 == 1) {
            best = i as u8;
        }
    }
    best | if x < 0.0 && best != 0 { 8 } else { 0 }
}

/// What a NaN in a row does: refuse the row, or store 0 in its place
/// (upstream nvfp4_store.zig:25 NanRule).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NanRule {
    #[default]
    Reject,
    Zero,
}

/// A group's scale: `max(amax / 6 / global, min_scale)` rounded to e4m3;
/// values clamp to ±`6 * 448 * global` first (upstream nvfp4_store.zig:31
/// Format).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Format {
    pub global: Option<f32>,
    pub min_scale: f32,
    pub nan: NanRule,
}

/// A NaN in a row with [`NanRule::Reject`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    #[allow(non_camel_case_types)]
    NaN,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NaN => "NaN",
        })
    }
}

impl std::error::Error for Error {}

/// One row of `x` (a multiple of 16 long) into codes (two a byte, even
/// index low) and e4m3 scales (upstream nvfp4_store.zig:34 quantize).
///
/// # Errors
/// [`Error::NaN`] when the row contains a NaN and the format's rule rejects
/// it.
///
/// # Panics
/// When the slices' lengths disagree with whole groups (upstream asserts).
pub fn quantize(f: Format, x: &[f32], codes: &mut [u8], scales: &mut [u8]) -> Result<(), Error> {
    assert!(
        x.len() % GROUP == 0
            && codes.len() == x.len() / 2
            && scales.len() == x.len() / GROUP
    );
    let g: f64 = f.global.map(f64::from).unwrap_or(1.0);
    let top = MAX_CODE * MAX_SCALE * g;
    for b in 0..x.len() / GROUP {
        let mut v = [0.0f64; GROUP];
        for (j, slot) in v.iter_mut().enumerate() {
            let e = x[b * GROUP + j];
            if e.is_nan() && f.nan == NanRule::Reject {
                return Err(Error::NaN);
            }
            *slot = if e.is_nan() {
                0.0
            } else {
                f64::from(e).clamp(-top, top)
            };
        }
        let mut amax: f64 = 0.0;
        for &e in &v {
            amax = amax.max(e.abs());
        }
        let code = e4m3_from_f32(
            (amax / MAX_CODE / g).max(f64::from(f.min_scale)) as f32,
        );
        scales[b] = code;
        let s = fp8::e4m3(code) * g;
        for (j, &e) in v.iter().enumerate() {
            let n = if s == 0.0 { 0 } else { e2m1_code(e / s) };
            let at = b * GROUP + j;
            if at % 2 == 0 {
                codes[at / 2] = n;
            } else {
                codes[at / 2] |= n << 4;
            }
        }
    }
    Ok(())
}

/// The stored row's values: code * scale (* global) (upstream
/// nvfp4_store.zig:58 dequantize).
pub fn dequantize(f: Format, codes: &[u8], scales: &[u8], out: &mut [f64]) {
    let g: f64 = f.global.map(f64::from).unwrap_or(1.0);
    for (i, o) in out.iter_mut().enumerate() {
        let byte = codes[i / 2];
        let n: u8 = if i % 2 == 0 { byte & 0xF } else { byte >> 4 };
        *o = nvfp4::e2m1(n) * fp8::e4m3(scales[i / GROUP]) * g;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::zig_random::Random;

    /// Upstream draws `std.Random.floatNorm(f64)`, which is ziggurat in Zig
    /// 0.17; the port's walk derives a normal draw from two of the same
    /// `Random::float` draws by Box-Muller. The assertions are properties of
    /// the quantization, not pinned to the stream's exact values.
    fn normal(rng: &mut Random) -> f64 {
        let u1 = rng.float().max(f64::MIN_POSITIVE);
        let u2 = rng.float();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Upstream: `nvfp4_store.zig:67  test "nvfp4 store: e2m1 rounds to the
    /// nearest code, ties to even, and saturates"`.
    #[test]
    fn e2m1_rounds_to_the_nearest_code_ties_to_even_and_saturates() {
        let cases: [(f64, f64); 13] = [
            (0.2, 0.0),
            (0.25, 0.0),
            (0.26, 0.5),
            (0.75, 1.0),
            (1.25, 1.0),
            (1.75, 2.0),
            (2.5, 2.0),
            (3.5, 4.0),
            (5.0, 4.0),
            (5.1, 6.0),
            (9.0, 6.0),
            (-2.6, -3.0),
            (-0.1, 0.0),
        ];
        for (x, want) in cases {
            assert_eq!(nvfp4::e2m1(e2m1_code(x)), want);
        }
        // Planted: truncation toward zero would give 0.5 for 0.75 and 4 for 5.1.
        assert!(nvfp4::e2m1(e2m1_code(0.75)) != 0.5);
        assert!(nvfp4::e2m1(e2m1_code(5.1)) != 4.0);
    }

    /// Upstream: `nvfp4_store.zig:74  test "nvfp4 store: a stored row's error
    /// stays within half a step of its group's scale, with and without a
    /// global scale"`.
    #[test]
    fn a_stored_rows_error_stays_within_half_a_step_of_its_groups_scale_with_and_without_a_global_scale()
    {
        let mut prng = Random::new(11);
        let mut x = [0f32; 128];
        for v in x.iter_mut() {
            *v = (normal(&mut prng) * 3.0) as f32;
        }
        x[5] = 0.0;
        x[17] = -40.0; // one loud value: its group's scale grows, the others' do not
        // The global scale puts the row's amax at e4m3's top (40 / 6 / global = 448).
        let formats = [
            Format::default(),
            Format {
                global: Some((40.0 / (6.0 * 448.0)) as f32),
                ..Format::default()
            },
        ];
        for f in formats {
            let mut codes = [0u8; 64];
            let mut scales = [0u8; 8];
            let mut back = [0f64; 128];
            quantize(f, &x, &mut codes, &mut scales).expect("no NaN");
            dequantize(f, &codes, &scales, &mut back);
            for (b, &scale) in scales.iter().enumerate() {
                let s = fp8::e4m3(scale) * f.global.map(f64::from).unwrap_or(1.0);
                for i in b * GROUP..(b + 1) * GROUP {
                    let err = (back[i] - f64::from(x[i])).abs();
                    // Half a step is at most 1 scale (steps 0.5, 1, 2); e4m3
                    // rounding of the scale adds up to 6/16.
                    assert!(err <= s * (1.0 + 6.0 / 16.0) + 1e-12);
                }
            }
            assert_eq!(back[5], 0.0);
            assert!((back[17] + 40.0).abs() <= 40.0 / 6.0);
        }
    }

    /// Upstream: `nvfp4_store.zig:100  test "nvfp4 store: a global scale too
    /// small for a group saturates its e4m3 scale (planted: the bound
    /// breaks)"`.
    #[test]
    fn a_global_scale_too_small_for_a_group_saturates_its_e4m3_scale() {
        let mut x = [1f32; 16];
        x[0] = 40.0;
        let mut codes = [0u8; 8];
        let mut scales = [0u8; 1];
        let mut back = [0f64; 16];
        let f = Format {
            global: Some(0.01),
            ..Format::default()
        }; // 40 / 6 / 0.01 = 667 > 448: the scale clips
        quantize(f, &x, &mut codes, &mut scales).expect("no NaN");
        dequantize(f, &codes, &scales, &mut back);
        assert!((back[0] - 40.0).abs() > 448.0 * 0.01);
    }

    /// Upstream: `nvfp4_store.zig:112  test "nvfp4 store: infinities saturate
    /// at 6 * 448 (planted: before, inf / scale encoded as 0)"`.
    #[test]
    fn infinities_saturate_at_6_times_448() {
        let mut x = [1f32; 16];
        x[0] = f32::INFINITY;
        x[1] = f32::NEG_INFINITY;
        let mut codes = [0u8; 8];
        let mut scales = [0u8; 1];
        let mut back = [0f64; 16];
        quantize(Format::default(), &x, &mut codes, &mut scales).expect("no NaN");
        dequantize(Format::default(), &codes, &scales, &mut back);
        assert_eq!(back[0], 6.0 * 448.0);
        assert_eq!(back[1], -6.0 * 448.0);
        assert_eq!(back[2], 0.0); // 1 is under half a step of the saturated scale
        assert_eq!(e2m1_code(f64::INFINITY), 7);
        assert_eq!(e2m1_code(f64::NEG_INFINITY), 15);
    }

    /// Upstream: `nvfp4_store.zig:128  test "nvfp4 store: a NaN refuses the
    /// row, or stores 0 when the format says so"`.
    #[test]
    fn a_nan_refuses_the_row_or_stores_zero_when_the_format_says_so() {
        let mut x = [2f32; 16];
        x[3] = f32::NAN;
        let mut codes = [0u8; 8];
        let mut scales = [0u8; 1];
        let mut back = [0f64; 16];
        assert_eq!(
            quantize(Format::default(), &x, &mut codes, &mut scales),
            Err(Error::NaN)
        );
        let zero = Format {
            nan: NanRule::Zero,
            ..Format::default()
        };
        quantize(zero, &x, &mut codes, &mut scales).expect("NaN becomes 0");
        dequantize(Format::default(), &codes, &scales, &mut back);
        assert_eq!(back[3], 0.0);
        assert!((back[4] - 2.0).abs() <= 0.125); // 2 at its group's e4m3 scale
    }

    /// Upstream: `nvfp4_store.zig:141  test "nvfp4 store: a scale floor keeps
    /// a quiet group's scale at the floor (its values round to 0)"`.
    #[test]
    fn a_scale_floor_keeps_a_quiet_groups_scale_at_the_floor() {
        let x = [0.01f32; 16];
        let mut codes = [0u8; 8];
        let mut scales = [0u8; 1];
        let mut back = [0f64; 16];
        quantize(Format::default(), &x, &mut codes, &mut scales).expect("no NaN");
        dequantize(Format::default(), &codes, &scales, &mut back);
        assert!(back[0] > 0.0); // no floor: the scale follows the group down
        let floor = Format {
            min_scale: 0.1,
            ..Format::default()
        };
        quantize(floor, &x, &mut codes, &mut scales).expect("no NaN");
        dequantize(Format::default(), &codes, &scales, &mut back);
        assert_eq!(e4m3_from_f32(0.1), scales[0]);
        assert_eq!(back[0], 0.0);
    }
}
