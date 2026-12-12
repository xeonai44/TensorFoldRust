//! Packed dense linears (glm_mm's tile_packed input): bf16 rows as symmetric
//! 4, 6 or 8-bit codes with fp16 scales.
//!
//! Port of `zig/src/families/glm/cuda_qpack.zig` (93 lines). Stable Rust has
//! no `f16`, so the scale's encode/decode are the exact bit conversions here.

fn bf16_value(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// x rounded to the nearest integer, halves to even.
fn round_even(x: f32) -> f32 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 {
        return f + 1.0;
    }
    if d < 0.5 {
        return f;
    }
    if f.rem_euclid(2.0) == 0.0 { f } else { f + 1.0 }
}

/// The f16 nearest `v` (ties to even) as its bit pattern.
fn f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let full = mant | 0x80_0000;
        let drop = 13 + shift;
        if drop >= 32 {
            return sign;
        }
        let mut m = full >> drop;
        let rem = full & ((1u32 << drop) - 1);
        let half = 1u32 << (drop - 1);
        if rem > half || (rem == half && m & 1 == 1) {
            m += 1;
        }
        return sign | m as u16;
    }
    let mut m = mant >> 13;
    let rem = mant & 0x1fff;
    let mut e = unbiased;
    if rem > 0x1000 || (rem == 0x1000 && m & 1 == 1) {
        m += 1;
        if m == 0x400 {
            m = 0;
            e += 1;
        }
    }
    if e > 15 {
        return sign | 0x7c00;
    }
    sign | (((e + 15) as u16) << 10) | m as u16
}

/// The f32 an f16 bit pattern means.
fn f16_value(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // subnormal: mant * 2^-24
        let value = mant as f32 * f32::from_bits(0x3380_0000);
        return if bits & 0x8000 != 0 { -value } else { value };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// bf16 rows `[n, k]` -> symmetric `bits`-bit codes + 2^(bits-1), absmax fp16
/// scales per 64 (halves to even).
///
/// Upstream: `cuda_qpack.zig:19  pub fn quantize`.
pub fn quantize(bits: u8, src: &[u16], n: usize, k: usize, words: &mut [u32], scales: &mut [u16]) {
    let half: i32 = 1 << (bits - 1);
    let qmax: f32 = (half - 1) as f32;
    let wpc: usize = bits as usize / 2;
    let groups = k / 64;
    for r in 0..n {
        let row = &src[r * k..][..k];
        for g in 0..groups {
            let mut amax: f32 = 0.0;
            for &h in &row[g * 64..][..64] {
                amax = amax.max(bf16_value(h).abs());
            }
            let s16 = f16_bits(amax / qmax);
            scales[r * groups + g] = s16;
            let sc = f16_value(s16);
            for c in 0..4 {
                let mut q = [0u32; 16];
                for (i, slot) in q.iter_mut().enumerate() {
                    let v = bf16_value(row[g * 64 + c * 16 + i]);
                    let t: i32 = if sc == 0.0 {
                        0
                    } else {
                        round_even(v / sc).clamp(-qmax, qmax) as i32
                    };
                    *slot = (t + half) as u32;
                }
                let at = ((r * groups + g) * 4 + c) * wpc;
                pack(bits, &q, &mut words[at..][..wpc]);
            }
        }
    }
}

/// Pack 16 codes into `out` for the bit width.
fn pack(bits: u8, q: &[u32; 16], out: &mut [u32]) {
    out.fill(0);
    match bits {
        4 => {
            for i in 0..16 {
                out[i / 8] |= q[i] << (4 * (i % 8));
            }
        }
        8 => {
            for i in 0..16 {
                out[i / 4] |= q[i] << (8 * (i % 4));
            }
        }
        _ => {
            for i in 0..15 {
                out[i / 5] |= q[i] << (6 * (i % 5));
            }
            for (j, o) in out.iter_mut().take(3).enumerate() {
                *o |= ((q[15] >> (2 * j)) & 3) << 30;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::test_rng::Rng;

    fn float_norm(r: &mut Rng) -> f64 {
        let u1 = 1.0 - r.float();
        let u2 = r.float();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Mirrors cuda_qpack.zig:61: values and scales round trip (4, 6, 8 bits).
    #[test]
    fn values_and_scales_round_trip_at_every_width() {
        let mut rng = Rng::new(7);
        let n = 3;
        let k = 128;
        let mut src = [0u16; 3 * 128];
        for h in &mut src {
            let x = (float_norm(&mut rng) * 0.02) as f32;
            *h = (x.to_bits() >> 16) as u16;
        }
        src[5] = 0; // a zero inside a group
        for bits in [4u8, 6, 8] {
            let mut words = vec![0u32; n * k * bits as usize / 32];
            let mut scales = [0u16; 3 * 128 / 64];
            quantize(bits, &src, n, k, &mut words, &mut scales);
            let half: i32 = 1 << (bits - 1);
            let qmax: f32 = (half - 1) as f32;
            let wpc = bits as usize / 2;
            for c in 0..n * k / 16 {
                let p = &words[c * wpc..][..wpc];
                for i in 0..16 {
                    let raw: u32 = match bits {
                        4 => (p[i / 8] >> (4 * (i % 8))) & 15,
                        8 => (p[i / 4] >> (8 * (i % 4))) & 255,
                        _ => {
                            if i < 15 {
                                (p[i / 5] >> (6 * (i % 5))) & 63
                            } else {
                                (p[0] >> 30) | ((p[1] >> 30) << 2) | ((p[2] >> 30) << 4)
                            }
                        }
                    };
                    let sc = f16_value(scales[c / 4]);
                    let got = (raw as i32 - half) as f32 * sc;
                    let want = bf16_value(src[c * 16 + i]);
                    assert!(
                        (got - want).abs() <= sc * 0.5 + 1e-7,
                        "bits {bits} c {c} i {i}: {got} vs {want}"
                    );
                    assert!(((raw as i32 - half) as f32).abs() <= qmax);
                }
            }
        }
    }

    /// Upstream has no walk for the f16 conversion; this one pins its exact
    /// grid, ties, subnormals and specials.
    #[test]
    fn the_f16_scale_conversion_is_exact() {
        for (v, bits) in [
            (0.0f32, 0x0000u16),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (65504.0, 0x7bff),
            (2f32.powi(-24), 0x0001),
            (2f32.powi(-14), 0x0400),
        ] {
            assert_eq!(f16_bits(v), bits, "encode {v}");
            assert_eq!(f16_value(bits), v, "decode {bits}");
        }
        // past the largest f16 the encode overflows to infinity
        assert_eq!(f16_bits(65520.0), 0x7c00);
        assert_eq!(f16_value(0x7c00), f32::INFINITY);
        assert!(f16_value(0x8000).is_sign_negative());
        // a tie between 1.0 and the next f16 goes to even (1.0)
        assert_eq!(f16_bits(1.0 + 2f32.powi(-11)), 0x3c00);
        assert!(f16_value(f16_bits(f32::NAN)).is_nan());
        assert_eq!(f16_value(f16_bits(f32::INFINITY)), f32::INFINITY);
    }

    /// Upstream has no walk for the signs; this one pins round_even's ties.
    #[test]
    fn round_even_rounds_halves_to_even_both_ways() {
        assert_eq!(round_even(2.5), 2.0);
        assert_eq!(round_even(3.5), 4.0);
        assert_eq!(round_even(-2.5), -2.0);
        assert_eq!(round_even(-3.5), -4.0);
        assert_eq!(round_even(2.4), 2.0);
        assert_eq!(round_even(2.6), 3.0);
    }
}
