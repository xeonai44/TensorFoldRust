//! transformers' static YaRN rope for 64 rotary dims: the frequencies and
//! the attention factor cos and sin carry.
//!
//! Port of `zig/src/core/rope_yarn.zig` (52 lines).

/// A YaRN table: 32 frequencies and the attention scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    pub freq: [f32; 32],
    pub scale: f32,
}

/// `_compute_yarn_parameters` (beta 32, 1; truncated ends) in fp32
/// (upstream rope_yarn.zig:5 yarn).
pub fn yarn(base: f64, factor: f64, trained: usize) -> Yarn {
    let dim: f64 = 64.0;
    let tp = trained as f64;
    let dim_of = |rot: f64, b: f64, max_pos: f64| -> f64 {
        64.0 * (max_pos / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * b.ln())
    };
    let low = dim_of(32.0, base, tp).floor().max(0.0);
    let mut high = dim_of(1.0, base, tp).ceil().min(dim - 1.0);
    if low == high {
        high += 0.001;
    }
    let mut out = [0f32; 32];
    for (k, o) in out.iter_mut().enumerate() {
        let kf = k as f64;
        let pos_freq: f32 = base.powf((2.0 * kf / dim) as f32 as f64) as f32;
        let extra: f32 = 1.0 / pos_freq;
        let inter: f32 = 1.0 / (factor as f32 * pos_freq);
        let ef: f32 = 1.0 - (((kf - low) / (high - low)).clamp(0.0, 1.0) as f32);
        *o = inter * (1.0 - ef) + extra * ef;
    }
    Yarn {
        freq: out,
        scale: (0.1 * factor.ln() + 1.0) as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(got: &[f32], want: &[u32]) {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            if g.to_bits() != *w {
                eprintln!("word {i}: got {:08x} want {:08x}", g.to_bits(), w);
            }
            assert_eq!(*w, g.to_bits(), "word {i}");
        }
    }

    #[test]
    fn qwen36s_yarn_table_equals_transformers_word_for_word() {
        // upstream rope_yarn.zig:20's test (transformers 5.19.0, fp32 words)
        let torch: [u32; 32] = [
            0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f, 0x3cf11177,
            0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed, 0x3a6301e2, 0x39f8a364,
            0x3986b53e, 0x3910058b, 0x38975c0d, 0x381b7e06, 0x379ac368, 0x3712f6ed, 0x36812dab, 0x361c1fc4,
            0x35bcb0c1, 0x35640cc6, 0x3509cf4a, 0x34a68e4c, 0x34494c57, 0x33f3499d, 0x3393048e, 0x3331af44,
        ];
        let y = yarn(10000000.0, 4.0, 262144);
        words(&y.freq, &torch);
        assert_eq!(y.scale, 1.138629436111989f64 as f32);
    }

    #[test]
    fn sensenova_loop_9bs_yarn_table_equals_transformers_word_for_word() {
        // upstream rope_yarn.zig:37's test (transformers 5.14.1)
        let torch: [u32; 32] = [
            0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f, 0x3cf11177,
            0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed, 0x3a6301e2, 0x3a009b22,
            0x399111f4, 0x3922ce9d, 0x38b5a1aa, 0x384939ae, 0x37dd1727, 0x37707cc9, 0x37012dab, 0x369c1fc4,
            0x363cb0c1, 0x35e40cc6, 0x3589cf4a, 0x35268e4c, 0x34c94c57, 0x3473499d, 0x3413048e, 0x33b1af44,
        ];
        let y = yarn(10000000.0, 2.0, 262144);
        words(&y.freq, &torch);
        assert_eq!(y.scale.to_bits(), 0x3f88df4e);
    }
}
