//! Nemotron's 1,024-thread training scan host math: bf16 value conversion
//! and the core rounding contract.
//!
//! Port of `zig/src/families/nemotron/train_check.zig` (347 lines) — the
//! host-tested bf16 helpers; the Metal forward/backward fixtures stay
//! device-bound gaps.

use tensorfold_core::bf16_round;

/// The fp32 value of bf16 bits as f64 (train_check.zig:19 `value`).
#[must_use]
pub fn value(v: u16) -> f64 {
    f32::from_bits((v as u32) << 16) as f64
}

/// fp32 to bf16 as core's bf16_round.bits rounds (train_check.zig:16 `bf`).
#[must_use]
pub fn bf(v: f32) -> u16 {
    bf16_round::bits(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors train_check.zig:336: bf is core's bits(), 0xffffffff gives a
    /// NaN, other words the plain + copy's bits.
    #[test]
    fn nemotron_ssm_backward_bf_is_cores_bits_0xffffffff_gives_a_nan_other_words_the_plain_copy_bits() {
        assert!(value(bf(f32::from_bits(0xffff_ffff))).is_nan());
        // Upstream's std.Random.DefaultPrng tail is replaced by SplitMix64:
        // the property under test is over arbitrary words, not the stream.
        let mut state: u64 = 1863;
        for i in 0..(1u32 << 19) {
            let w: u32 = if i < 1 << 18 {
                let tail = [0x7fffu32, 0x8000, 0x8001, 0xffff];
                ((i >> 2) << 16) | tail[(i & 3) as usize]
            } else {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                (z ^ (z >> 31)) as u32
            };
            let v = f32::from_bits(w);
            if v.is_nan() {
                assert!(value(bf(v)).is_nan(), "w={w:#010x}");
            } else {
                let want = ((w.wrapping_add(0x7fff).wrapping_add((w >> 16) & 1)) >> 16) as u16;
                assert_eq!(want, bf(v), "w={w:#010x}");
            }
        }
    }
}
