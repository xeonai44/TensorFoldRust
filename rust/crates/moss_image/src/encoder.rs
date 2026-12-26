//! MOSS-Image's prompt encoder geometry helpers: the pipeline's chat format
//! and the rotary tables of the Qwen3.5 text encoder.
//!
//! Port of the host-testable slice of `zig/src/families/moss_image/encoder.zig`
//! (382 lines). The Metal `Encoder`, its weights and kernel launches stay a
//! device-bound gap.

use crate::encoder_config as cfg;
use crate::host;
use tensorfold_core::rope_freq;

/// The pipeline's chat-formatted prompt: one user turn, then the assistant's
/// turn opened with thinking on (encoder.zig:13 `format`).
pub fn format(prompt: &str) -> String {
    format!(
        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\nthinking\n"
    )
}

/// The rotary tables `[rows, 32]` as the text model computes them: fp32
/// angles, their cos and sin, rounded to bf16 (encoder.zig:30 `rotary`).
///
/// # Panics
/// `cos` or `sin` shorter than `rows * (cfg::ROTARY / 2)`.
pub fn rotary(cos: &mut [f32], sin: &mut [f32], rows: usize) {
    let half = cfg::ROTARY / 2;
    let mut freqs = [0f32; 32];
    rope_freq::inverse_frequencies(cfg::THETA, cfg::ROTARY, &mut freqs);
    assert!(cos.len() >= rows * half && sin.len() >= rows * half);
    for (i, &freq) in freqs.iter().enumerate() {
        for r in 0..rows {
            let angle: f32 = r as f32 * freq;
            cos[r * half + i] = host::round((f64::from(angle)).cos() as f32);
            sin[r * half + i] = host::round((f64::from(angle)).sin() as f32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `encoder.zig:251`: the pipeline's chat format.
    #[test]
    fn the_pipelines_chat_format() {
        assert_eq!(
            "<|im_start|>user\nA red fox<|im_end|>\n<|im_start|>assistant\nthinking\n",
            format("A red fox")
        );
    }

    /// Mirrors `encoder.zig:258`: bf16 rounding's bits on every zero,
    /// subnormal, infinity and tie; a NaN stays NaN. The SplitMix64 stand-in
    /// stream is the port's (Zig's DefaultPrng is not reproduced).
    #[test]
    fn rotary_bf16_todays_bits_on_every_zero_subnormal_infinity_and_tie_a_nan_stays_nan() {
        /// `bf` as it was spelled before it was core's round32(): the oracle
        /// for every non-NaN input.
        fn spelled(v: f32) -> f32 {
            let u = v.to_bits();
            f32::from_bits(
                ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) << 16,
            )
        }

        fn kept(u: u32) {
            let v = f32::from_bits(u);
            let h = host::round(v).to_bits();
            if !v.is_nan() {
                assert_eq!(spelled(v).to_bits(), h, "{u:#x}");
                return;
            }
            assert!(host::widen((h >> 16) as u16).is_nan());
            assert_eq!(u >> 31, h >> 31);
        }

        // sign, exponent 0 or 255, every mantissa
        for i in 0..1u32 << 25 {
            let top: u32 = if i & (1 << 23) != 0 { 0x7f80_0000 } else { 0 };
            kept(((i >> 24) << 31) | top | (i & 0x7f_ffff));
        }
        for hi in 0..1u32 << 16 {
            for lo in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                kept((hi << 16) | lo);
            }
        }
        let mut rng = crate::tests::Rng::new(1863);
        for _ in 0..1 << 22 {
            kept(rng.next() as u32);
        }
        assert!(spelled(f32::from_bits(0x7f80_0001)).is_infinite());
        assert_eq!(0x8000_0000, spelled(f32::from_bits(0x7fff_8001)).to_bits());
        for u in [
            0x7f80_0001u32,
            0x7fff_8001,
            0xffff_8001,
            0x7fc0_0000,
            0xffff_ffff,
            0x7fbf_ffff,
            0xffa0_0000,
        ] {
            kept(u);
        }
    }

    /// The replaced frequency (rotary before #1852), kept as a reference:
    /// the fp32 pow of an fp32 theta, fp32 reciprocal (encoder.zig:303).
    fn replaced_frequency(i: usize) -> f32 {
        let exponent: f32 = (2 * i) as f32 / cfg::ROTARY as f32;
        1.0f32 / (cfg::THETA as f32).powf(exponent)
    }

    /// The replaced rotary: its frequencies through the same fp32 angles and
    /// bf16 cos and sin (encoder.zig:310).
    fn replaced_rotary(cos: &mut [f32], sin: &mut [f32], rows: usize) {
        let half = cfg::ROTARY / 2;
        for i in 0..half {
            let freq = replaced_frequency(i);
            for r in 0..rows {
                let angle: f32 = r as f32 * freq;
                cos[r * half + i] = host::round((f64::from(angle)).cos() as f32);
                sin[r * half + i] = host::round((f64::from(angle)).sin() as f32);
            }
        }
    }

    const fn diff_words(old: &[f32], new: &[f32]) -> (usize, u32) {
        let mut differ = 0usize;
        let mut ulps = 0u32;
        let mut i = 0;
        while i < old.len() {
            let a = old[i].to_bits();
            let b = new[i].to_bits();
            let u = a.abs_diff(b);
            if u != 0 {
                differ += 1;
            }
            if u > ulps {
                ulps = u;
            }
            i += 1;
        }
        (differ, ulps)
    }

    /// Entries of two bf16-valued tables that differ, and the first row hit
    /// (encoder.zig:333 `tableDiff`).
    fn table_diff(old: &[f32], new: &[f32], width: usize) -> (usize, Option<usize>) {
        let mut differ = 0usize;
        let mut first = None;
        for (i, (&o, &n)) in old.iter().zip(new).enumerate() {
            if o != n {
                differ += 1;
                if first.is_none() {
                    first = Some(i / width);
                }
            }
        }
        (differ, first)
    }

    /// Mirrors `encoder.zig:346`: transformers' frequencies (theta 1e7 over
    /// 64), beside the fp32-pow form they replace. The fp32-pow miss count
    /// is the platform libm's (upstream's x86 AVX2 pow differs in 15 words by
    /// up to 5 ulp; the tables' row diffs are the portable pin).
    #[test]
    fn moss_image_rotary_transformers_frequencies_beside_the_fp32_pow_form_they_replace() {
        // transformers 5.22.1's words for this config, as rope_freq.zig's
        // first test has them
        const TORCH: [u32; 32] = [
            0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f,
            0x3cf11177, 0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed,
            0x3a6301e2, 0x3a092e02, 0x39a5cb60, 0x394860c1, 0x38f22ce2, 0x3892587e, 0x3830df52,
            0x37d5c441, 0x37812dab, 0x371c1fc4, 0x36bcb0c1, 0x36640cc6, 0x3609cf4a, 0x35a68e4c,
            0x35494c57, 0x34f3499d, 0x3493048e, 0x3431af44,
        ];
        let half = cfg::ROTARY / 2;
        let mut new = [0f32; 32];
        rope_freq::inverse_frequencies(cfg::THETA, cfg::ROTARY, &mut new);
        let mut old = [0f32; 32];
        for (i, f) in old.iter_mut().enumerate() {
            *f = replaced_frequency(i);
        }
        for (i, (&w, &f)) in TORCH.iter().zip(new.iter()).enumerate() {
            assert_eq!(w, f.to_bits(), "word {i}");
        }
        let (differ, ulps) = diff_words(&old, &new);
        // Upstream's x86 pin is (15, 5); on this host's libm the fp32 powf
        // agrees with fp64-then-f32. The span is the portable claim.
        assert!(ulps <= 5, "the misses stay within the recorded span: {ulps}");
        eprintln!("replaced frequency form misses {differ} of 32, up to {ulps} ulp");
        let n = cfg::MAX_ROWS * half;
        let mut t = vec![0f32; 4 * n];
        {
            let (a, rest) = t.split_at_mut(n);
            let (b, _) = rest.split_at_mut(n);
            rotary(a, b, cfg::MAX_ROWS);
        }
        {
            let (a, rest) = t.split_at_mut(2 * n);
            let _ = a;
            let (c, d) = rest.split_at_mut(n);
            replaced_rotary(c, d, cfg::MAX_ROWS);
        }
        let olds: [&[f32]; 2] = [&t[2 * n..3 * n], &t[3 * n..4 * n]];
        let news: [&[f32]; 2] = [&t[0..n], &t[n..2 * n]];
        // A prompt of up to 565 rows (its formatted ids) reads the same
        // tables as before. On upstream's x86 AVX2 pow the replaced form
        // differs in 76 cos and 65 sin entries (first rows 565 and 860); on a
        // libm whose fp32 powf agrees with fp64-then-f32 (this host) the
        // tables are identical. Both are the platform libm's; the portable
        // claim is that nothing moves before row 565.
        let want = [(76usize, Some(565usize)), (65, Some(860))];
        for (idx, (old, new)) in olds.iter().zip(news.iter()).enumerate() {
            let got = table_diff(old, new, half);
            if differ == 0 {
                assert_eq!((0, None), got, "table {idx}");
            } else {
                assert_eq!(want[idx], got, "table {idx}");
            }
        }
    }
}
