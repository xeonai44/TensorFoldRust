//! Independent scalar reading of the mul1 circular stream, fragment
//! placement and 128-wide Hadamard rotations.
//!
//! Port of `zig/src/families/glm/cuda_mul1_oracle_test.zig` (55 lines).

/// A 128 by 128 weight block from a stored K-major trellis, with the two
/// original scale slices.
///
/// Upstream: `cuda_mul1_oracle_test.zig:5  pub fn block`.
#[expect(
    clippy::too_many_arguments,
    reason = "upstream's oracle signature carries eight parameters"
)]
pub fn block(
    bytes: &[u8],
    n: usize,
    halves: usize,
    kr: usize,
    nr: usize,
    su: &[u8],
    sv: &[u8],
    out: &mut [f64],
) {
    let words = 4 * halves;
    for a in 0..8 {
        for b in 0..8 {
            let base = ((kr / 16 + a) * (n / 16) + nr / 16 + b) * words * 4;
            let tile = &bytes[base..][..words * 4];
            let ring = halves * 128;
            for p in 0..256 {
                let end = if halves % 2 == 0 {
                    (p + 1) * halves / 2
                } else {
                    ((p + 1) * halves - (p + 1) % 2) / 2
                };
                let mut state: u32 = 0;
                for bit in 0..16 {
                    let at = (end + ring - 16 + bit) % ring;
                    let word =
                        u32::from_le_bytes(tile[at / 32 * 4..][..4].try_into().expect("a word"));
                    state = (state << 1) | ((word >> (31 - at % 32)) & 1);
                }
                let product = state.wrapping_mul(0x83DC_D12D);
                let mut sum: f64 = 1024.0;
                for j in 0..4 {
                    sum += f64::from((product >> (j * 8)) & 255);
                }
                let value = round_to_half(sum * half_to_f64(0x1eee) + half_to_f64(0xc931));
                let lane = p / 8;
                let slot = p % 8;
                let row = 2 * (lane % 4) + slot % 2 + 8 * (slot / 2 % 2);
                let col = lane / 4 + 8 * (slot / 4);
                out[(a * 16 + row) * 128 + b * 16 + col] = value;
            }
        }
    }
    transform(out, true);
    for (p, v) in out.iter_mut().enumerate() {
        *v *= half(su, kr + p / 128);
    }
    transform(out, false);
    for (p, v) in out.iter_mut().enumerate() {
        *v *= half(sv, nr + p % 128);
    }
}

fn half(bytes: &[u8], i: usize) -> f64 {
    half_to_f64(u16::from_le_bytes(
        bytes[i * 2..][..2].try_into().expect("a half"),
    ))
}

/// The f16 `bits` as f64; the primitive f16 is unstable on the pinned
/// toolchain, so the port decodes the bits itself.
fn half_to_f64(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let frac = f64::from(bits & 0x3ff) / 1024.0;
    match exp {
        0 => sign * frac * 2f64.powi(-14),
        0x1f => {
            if frac == 0.0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => sign * (1.0 + frac) * 2f64.powi(exp - 15),
    }
}

/// `value` rounded to f16 (nearest, ties to even) and widened back to f64,
/// exact for f16's normal range; the f16 encode the toolchain cannot do.
fn round_to_half(value: f64) -> f64 {
    assert!(
        value == 0.0 || (2f64.powi(-14)..=65504.0).contains(&value.abs()),
        "half rounding outside f16's normal range: {value}"
    );
    if value == 0.0 {
        return value;
    }
    let bits = value.to_bits();
    let sign = bits & 0x8000_0000_0000_0000;
    let mut exp = (bits >> 52) & 0x7ff;
    let man = bits & 0x000f_ffff_ffff_ffff;
    let lsb = (man >> 42) & 1;
    let rounded = man.wrapping_add(0x1ff_ffff_ffff + lsb);
    let man = if rounded >> 52 != 0 {
        exp += 1;
        0
    } else {
        rounded & !0x3ff_ffff_ffff
    };
    f64::from_bits(sign | (exp << 52) | man)
}

fn transform(values: &mut [f64], vertical: bool) {
    let norm = 1.0 / (128.0f64).sqrt();
    for line in 0..128usize {
        let mut sums = [0.0f64; 128];
        for (target, sum) in sums.iter_mut().enumerate() {
            for source in 0..128usize {
                let sign: f64 = if (target & source).count_ones() % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                let at = if vertical {
                    source * 128 + line
                } else {
                    line * 128 + source
                };
                *sum += (sign * norm) * values[at];
            }
        }
        for (target, value) in sums.into_iter().enumerate() {
            let at = if vertical {
                target * 128 + line
            } else {
                line * 128 + target
            };
            values[at] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the little-endian half read, the
    /// Hadamard transform's involution, and the zeroed block staying zero.
    #[test]
    fn the_reference_reads_halves_and_rotates_back() {
        assert_eq!(half(&[0x00, 0x3c], 0), 1.0);
        assert_eq!(half(&[0x00, 0x00, 0x00, 0xc0], 1), -2.0);
        assert_eq!(round_to_half(1.0), 1.0);
        assert_eq!(round_to_half(-2.0), -2.0);
        assert_eq!(round_to_half(2049.0), 2048.0);
        assert_eq!(round_to_half(2051.0), 2052.0);

        let mut v: Vec<f64> = (0..128 * 128).map(|i| (i as f64) * 0.5 - 3000.0).collect();
        let original = v.clone();
        transform(&mut v, true);
        transform(&mut v, true);
        for (got, want) in v.iter().zip(&original) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
        transform(&mut v, false);
        transform(&mut v, false);
        for (got, want) in v.iter().zip(&original) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    #[test]
    fn a_zero_scale_leaves_the_whole_block_zero() {
        let bytes = [0u8; 256];
        let su = [0u8; 256];
        let sv = [0u8; 256];
        let mut out = [7.0f64; 128 * 128];
        block(&bytes, 16, 1, 0, 0, &su, &sv, &mut out);
        assert!(out.iter().all(|v| *v == 0.0), "{:?}", &out[..8]);
    }
}
