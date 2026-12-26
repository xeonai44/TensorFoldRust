//! GLM-5.3-Flash's image tower: its bf16 rounding is core's bits().
//!
//! Port of the host-testable part of `zig/src/families/glm/vision.zig`
//! (512 lines): the two bf16 tests. The Metal tower (kernels, weights,
//! scratch, encode, rotary, attach) is GPU-bound and not ported here; the
//! shape and config already live in [`crate::vision_config`] and the names
//! plan in [`crate::vision_names`].

use tensorfold_core::bf16_round;

/// fp32 to bf16, round to nearest even (MLX's astype); NaN stays NaN.
///
/// Upstream: `vision.zig:421  pub const bf16 = bf16_round.bits`.
#[must_use]
pub fn bf16(v: f32) -> u16 {
    bf16_round::bits(v)
}

/// The fp32 value of bf16 bits (upstream `bf16_round.value`).
#[must_use]
pub fn value(h: u16) -> f32 {
    bf16_round::value(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's old spelling of bf16: the oracle for every input, NaN included.
    /// (`vision.zig:491  fn spelled`).
    fn spelled(x: f32) -> u16 {
        let b = x.to_bits();
        if b & 0x7fff_ffff > 0x7f80_0000 {
            return ((b >> 16) | 0x40) as u16;
        }
        (b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1) >> 16) as u16
    }

    fn kept(u: u32) {
        let v = f32::from_bits(u);
        let h = bf16(v);
        assert_eq!(spelled(v), h, "{u:#010x}");
        if v.is_nan() {
            assert!(value(h).is_nan());
        }
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        // upstream vision.zig:482
        assert_eq!(0x3f80, bf16(1.0));
        assert_eq!(0x3f80, bf16(f32::from_bits(0x3f80_8000))); // a tie to even (down)
        assert_eq!(0x3f82, bf16(f32::from_bits(0x3f81_8000))); // a tie to even (up)
        assert_eq!(0x3f81, bf16(f32::from_bits(0x3f80_8001)));
    }

    #[test]
    fn glm_vision_bf16_the_old_spellings_bits_on_every_zero_subnormal_infinity_nan_and_tie() {
        // upstream vision.zig:489
        for i in 0..(1u32 << 25) {
            let top: u32 = if i & (1 << 23) != 0 { 0x7f80_0000 } else { 0 };
            kept((i >> 24) << 31 | top | (i & 0x7f_ffff));
        }
        for hi in 0..(1u32 << 16) {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept(hi << 16 | lo);
            }
        }
        // a small deterministic PRNG (xorshift) stands in for Zig's DefaultPrng(1863)
        // over the same 2^22 words; the oracle is the spelling itself.
        let mut state: u32 = 1863;
        for _ in 0..(1usize << 22) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            kept(state);
        }
    }
}
