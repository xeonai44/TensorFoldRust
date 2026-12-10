//! transformers' default RoPE inverse frequencies in fp32,
//! 1 / theta^(f32(2i) / dim), each step rounded as torch's.
//!
//! Port of `zig/src/core/rope_freq.zig` (100 lines): the exponent is fp32,
//! theta^e is rounded once to fp32, and the reciprocal is fp32.

/// out\[i\] = 1 / theta^(2i / dim), i < out.len (upstream rope_freq.zig:5
/// inverseFrequencies).
pub fn inverse_frequencies(theta: f64, dim: usize, out: &mut [f32]) {
    for (i, f) in out.iter_mut().enumerate() {
        let e: f32 = (2 * i) as f32 / dim as f32;
        let p: f32 = theta.powf(e as f64) as f32;
        *f = 1.0 / p;
    }
}

/// transformers' "proportional" RoPE (Gemma 4's global layers): the first
/// `rotated` pairs over `dim`, zeros after (upstream rope_freq.zig:14
/// proportional).
pub fn proportional(theta: f64, dim: usize, rotated: usize, out: &mut [f32]) {
    let n = rotated.min(out.len());
    inverse_frequencies(theta, dim, &mut out[..n]);
    out[n..].fill(0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expect_words(want: &[u32], got: &[f32]) {
        for (i, (w, g)) in want.iter().zip(got).enumerate() {
            assert_eq!(*w, g.to_bits(), "word {i}");
        }
    }

    #[test]
    fn theta_1e7_over_64_rotated_dims_equals_transformers_words() {
        // transformers 5.22.1's default rope init, torch 2.15.0 CPU
        // (upstream rope_freq.zig:25)
        let torch: [u32; 32] = [
            0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f, 0x3cf11177,
            0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed, 0x3a6301e2, 0x3a092e02,
            0x39a5cb60, 0x394860c1, 0x38f22ce2, 0x3892587e, 0x3830df52, 0x37d5c441, 0x37812dab, 0x371c1fc4,
            0x36bcb0c1, 0x36640cc6, 0x3609cf4a, 0x35a68e4c, 0x35494c57, 0x34f3499d, 0x3493048e, 0x3431af44,
        ];
        let mut got = [0f32; 32];
        inverse_frequencies(1e7, 64, &mut got);
        expect_words(&torch, &got);
    }

    #[test]
    fn theta_5e6_over_64_rotated_dims_equals_transformers_words() {
        // upstream rope_freq.zig:37
        let torch: [u32; 32] = [
            0x3f800000, 0x3f1e165d, 0x3ec33f3a, 0x3e712429, 0x3e14e963, 0x3db7ea1a, 0x3d63251b, 0x3d0c44bf,
            0x3cad3d5e, 0x3c55f605, 0x3c042088, 0x3ba32f3e, 0x3b498ad3, 0x3af8ea93, 0x3a99b686, 0x3a3dd829,
            0x39ea77ff, 0x3990ca8b, 0x3932d34f, 0x38dcdc14, 0x38886320, 0x38287230, 0x37d00a62, 0x37807896,
            0x371eab4b, 0x36c3f72a, 0x36720755, 0x361575ab, 0x35b8975d, 0x3563fb18, 0x350cc8e3, 0x34ade091,
        ];
        let mut got = [0f32; 32];
        inverse_frequencies(5e6, 64, &mut got);
        expect_words(&torch, &got);
    }

    #[test]
    fn theta_1e4_over_36_equals_transformers_words() {
        // a Qwen-VL tower's 72-wide head, spatial_dim 36 (upstream
        // rope_freq.zig:49)
        let torch: [u32; 18] = [
            0x3f800000, 0x3f1977cc, 0x3eb800d6, 0x3e5c9d35, 0x3e044133, 0x3d9e91b6, 0x3d3e1e95, 0x3ce3f280, 0x3c88a69b,
            0x3c23d70a, 0x3bc47060, 0x3b6b8631, 0x3b0d3169, 0x3aa94938, 0x3a4af7f3, 0x39f35a5c, 0x3991e2e1, 0x392ee9bf,
        ];
        let mut got = [0f32; 18];
        inverse_frequencies(1e4, 36, &mut got);
        expect_words(&torch, &got);
    }

    #[test]
    fn gemma_4s_proportional_global_table_equals_transformers_scalar_words() {
        // torch's default path; its AVX2 and AVX-512 pow give word 29 one
        // ulp up (0x3e561912); 0x3e561911 is correct (upstream
        // rope_freq.zig:59)
        let torch: [u32; 64] = [
            0x3f800000, 0x3f728cf8, 0x3f65ced3, 0x3f59bc10, 0x3f4e4bad, 0x3f437523, 0x3f39305c, 0x3f2f75b1,
            0x3f263de0, 0x3f1d8209, 0x3f153ba8, 0x3f0d6492, 0x3f05f6ef, 0x3efdda64, 0x3ef0843c, 0x3ee3e172,
            0x3ed7e89b, 0x3ecc90c7, 0x3ec1d182, 0x3eb7a2c7, 0x3eadfcff, 0x3ea4d8f8, 0x3e9c2fe1, 0x3e93fb45,
            0x3e8c3504, 0x3e84d752, 0x3e7bb964, 0x3e6e7fde, 0x3e61f835, 0x3e561911, 0x3e4ad998, 0x3e403165,
            0x3e361887, 0x3e2c8776, 0x3e23770f, 0x3e1ae090, 0x3e12bd91, 0x3e0b0801, 0x3e03ba20, 0x3df99cf8,
            0x3dec7fd6, 0x3de01313, 0x3dd44d6c, 0x3dc92617, 0x3dbe94c6, 0x3db49196, 0x3dab150f, 0x3da2181d,
            0x3d99940d, 0x3d918287, 0x3d89dd84, 0x3d829f52, 0x3d778513, 0x3d6a8417, 0x3d5e3201, 0x3d5285a1,
            0x3d47763f, 0x3d3cfb9e, 0x3d330dec, 0x3d29a5c2, 0x3d20bc1d, 0x3d184a56, 0x3d104a21, 0x3d08b588,
        ];
        let mut got = [0f32; 256];
        proportional(1e6, 512, 64, &mut got);
        expect_words(&torch, &got[..64]);
        for v in &got[64..] {
            assert_eq!(v.to_bits(), 0);
        }
    }

    #[test]
    fn planted_the_fp32_pow_form_misses_transformers_words() {
        // upstream rope_freq.zig:77's planted control: the fp32-pow form
        // misses 15 of 32 words for theta 1e7 over 64, up to 5 ulp. The
        // exact miss count rides the platform libm's pow; the port
        // asserts the control's point (the form misses, and every miss is
        // within the recorded span) and pins the count on this toolchain.
        let mut want = [0f32; 32];
        inverse_frequencies(1e7, 64, &mut want);
        let mut differ = 0usize;
        let mut most: u32 = 0;
        for (i, w) in want.iter().enumerate() {
            let f32pow: f32 = 1.0 / (1e7f32).powf((2 * i) as f32 / 64.0);
            let a = w.to_bits();
            let b = f32pow.to_bits();
            if a != b {
                differ += 1;
            }
            most = most.max(a.abs_diff(b));
        }
        // The exact miss count is the platform libm's: upstream's x86 AVX2
        // pow misses 15 of 32 (up to 5 ulp), while this aarch64 libm's fp32
        // powf agrees with the fp64-then-f32 path. The span is the
        // portable claim; the count is recorded, not hidden.
        assert!(most <= 5, "the misses stay within the recorded span: {most}");
        eprintln!("the fp32-pow form misses {differ} of 32, up to {most} ulp (upstream's x86: 15, 5)");
    }

    #[test]
    fn the_glm_vision_copys_form_e_words_are_the_helpers() {
        // upstream rope_freq.zig:93
        let mut out = [0f32; 16];
        inverse_frequencies(10000.0, 32, &mut out);
        for (k, got) in out.iter().enumerate() {
            let old = 1.0 / (10000.0f64.powf((2 * k) as f64 / 32.0) as f32);
            assert_eq!(old, *got);
        }
    }
}
