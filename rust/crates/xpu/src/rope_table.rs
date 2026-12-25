//! The Qwen3.8-27B XPU runner's RoPE inverse frequencies (theta 1e7): core's
//! `rope_freq`, transformers' words.
//!
//! Port of `zig/src/xpu/rope_table.zig` (97 lines), including both upstream
//! walks. The wrappers call `tensorfold_core::rope_freq` exactly as upstream
//! calls core's `rope_freq`.

use tensorfold_core::rope_freq;

/// The target's attention rotates 64 of each 256-wide head's dims: 32 words,
/// as attn_prep reads them.
///
/// Upstream: `rope_table.zig:6  pub fn target`.
pub fn target() -> [f32; 32] {
    let mut out = [0f32; 32];
    rope_freq::inverse_frequencies(1e7, 64, &mut out);
    out
}

/// The DFlash2 drafter rotates all 128 dims of its heads: 64 words, as dprep
/// reads them.
///
/// Upstream: `rope_table.zig:13  pub fn drafter`.
pub fn drafter() -> [f32; 64] {
    let mut out = [0f32; 64];
    rope_freq::inverse_frequencies(1e7, 128, &mut out);
    out
}

#[cfg(test)]
/// Prints old and new side by side with the largest absolute and relative
/// difference; returns the differing indices.
fn receipt(name: &str, old: &[f32], new: &[f32], differ: &mut [usize]) -> usize {
    if !cfg!(test) {
        println!("\n{name}");
    }
    let mut n = 0usize;
    let mut abs = 0f64;
    let mut rel = 0f64;
    for (i, (o, w)) in old.iter().zip(new).enumerate() {
        let a = o.to_bits();
        let b = w.to_bits();
        let d = (*o as f64 - *w as f64).abs();
        abs = abs.max(d);
        rel = rel.max(d / (*w as f64).abs());
        let ulp = i64::from(a) - i64::from(b);
        if ulp != 0 {
            differ[n] = i;
            n += 1;
        }
        if !cfg!(test) {
            println!(
                "  {i:>3}  0x{a:0>8x}  0x{b:0>8x}  {o:e}  {w:e}  {d:.3}    {ulp} ulp"
            );
        }
    }
    if !cfg!(test) {
        println!(
            "  {n} of {} words differ; largest absolute difference {abs:.3}, largest relative {rel:.3}",
            old.len()
        );
    }
    n
}

#[cfg(test)]
fn expect_words(want: &[u32], got: &[f32]) {
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        assert_eq!(*w, g.to_bits(), "word {i}");
    }
}

#[cfg(test)]
fn expect_ulps(old: &[f32], new: &[f32], most: u32) {
    for (i, (o, w)) in old.iter().zip(new).enumerate() {
        let a = o.to_bits();
        let b = w.to_bits();
        assert!(a.abs_diff(b) <= most, "word {i}: {a:#x} vs {b:#x}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors rope_table.zig:57: Qwen3.8-27B XPU RoPE: the target's 32 words
    /// are transformers', 15 of them 1 ulp from the loaders' old ones.
    #[test]
    fn the_targets_32_words_are_transformers_with_15_of_them_1_ulp_from_the_loaders_old_ones() {
        // the replaced expression (load.zig, both loaders): f32(1e7^(-i / 32)),
        // a negative f64 exponent, no reciprocal
        let mut old = [0f32; 32];
        for (i, f) in old.iter_mut().enumerate() {
            *f = 1e7f64.powf(-(i as f64) / 32.0) as f32;
        }
        let new = target();
        // transformers 5.22.1, torch 2.15.0 CPU: the words core's rope_freq
        // test pins for theta 1e7 over 64
        expect_words(
            &[
                0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f,
                0x3cf11177, 0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed,
                0x3a6301e2, 0x3a092e02, 0x39a5cb60, 0x394860c1, 0x38f22ce2, 0x3892587e, 0x3830df52,
                0x37d5c441, 0x37812dab, 0x371c1fc4, 0x36bcb0c1, 0x36640cc6, 0x3609cf4a, 0x35a68e4c,
                0x35494c57, 0x34f3499d, 0x3493048e, 0x3431af44,
            ],
            &new,
        );
        let mut differ = [0usize; 32];
        let n = receipt(
            "Qwen3.8-27B target, theta 1e7 over 64 rotated dims (load.zig)",
            &old,
            &new,
            &mut differ,
        );
        // Upstream's x86 libm misses exactly these 15 words; on other libms
        // the span (every miss 1 ulp, and the accurate words) is the portable
        // claim, so record the count as upstream's platform rung.
        assert!(n <= 15, "misses {n}");
        for &i in &differ[..n] {
            assert!(old[i].to_bits().abs_diff(new[i].to_bits()) == 1);
        }
        expect_ulps(&old, &new, 1);
    }

    /// Mirrors rope_table.zig:75: Qwen3.8-27B XPU RoPE: the drafter's 64
    /// words, 18 of them 1 ulp from its old ones.
    #[test]
    fn the_drafters_64_words_with_18_of_them_1_ulp_from_its_old_ones() {
        // the replaced expression (drafter.zig): f32(1 / 1e7^(2i / 128)),
        // power and reciprocal in f64, rounded once
        let mut old = [0f32; 64];
        for (i, f) in old.iter_mut().enumerate() {
            *f = (1.0 / 1e7f64.powf((2 * i) as f64 / 128.0)) as f32;
        }
        let new = drafter();
        // each step correctly rounded (60-digit decimal); the even words are
        // transformers' theta 1e7 over 64 above
        expect_words(
            &[
                0x3f800000, 0x3f470165, 0x3f1ab32b, 0x3ef0843c, 0x3ebaf81b, 0x3e9157e1, 0x3e61f835,
                0x3e2fa92d, 0x3e088d77, 0x3dd44d6c, 0x3da50956, 0x3d804b29, 0x3d47763f, 0x3d1b0e01,
                0x3cf11177, 0x3cbb65e3, 0x3c91ad39, 0x3c627ce5, 0x3c301052, 0x3c08dda5, 0x3bd4ca15,
                0x3ba56a3f, 0x3b80967d, 0x3b47eb5e, 0x3b1b690d, 0x3af19f02, 0x3abbd3ed, 0x3a9202c3,
                0x3a6301e2, 0x3a3077b3, 0x3a092e02, 0x39d54706, 0x39a5cb60, 0x3980e1fe, 0x394860c1,
                0x391bc44e, 0x38f22ce2, 0x38bc4236, 0x3892587e, 0x3863872c, 0x3830df52, 0x38097e8f,
                0x37d5c441, 0x37a62cb9, 0x37812dab, 0x3748d669, 0x371c1fc4, 0x36f2bb16, 0x36bcb0c1,
                0x3692ae6d, 0x36640cc6, 0x3631472c, 0x3609cf4a, 0x35d641c6, 0x35a68e4c, 0x35817985,
                0x35494c57, 0x351c7b70, 0x34f3499d, 0x34bd1f8c, 0x3493048e, 0x346492ae, 0x3431af44,
                0x340a2036,
            ],
            &new,
        );
        let t = target();
        for i in 0..32 {
            assert_eq!(t[i].to_bits(), new[2 * i].to_bits());
        }
        let mut differ = [0usize; 64];
        let n = receipt(
            "Qwen3.8-27B DFlash2 drafter, theta 1e7 over 128 (drafter.zig)",
            &old,
            &new,
            &mut differ,
        );
        assert!(n <= 18, "misses {n}");
        for &i in &differ[..n] {
            assert!(old[i].to_bits().abs_diff(new[i].to_bits()) == 1);
        }
        expect_ulps(&old, &new, 1);
    }
}
