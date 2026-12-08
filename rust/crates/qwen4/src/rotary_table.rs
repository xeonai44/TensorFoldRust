//! One stored FP32 rotary table, transformers' inverse frequencies from
//! core's rope_freq, uploaded by either backend.
//!
//! Port of `zig/src/families/qwen4/rotary_table.zig` (119 lines): the
//! three header words then the half-dim's frequencies, checked against
//! transformers' exact words and against the old expression's 1-ulp moves.

use tensorfold_core::rope_freq;

/// The table's refusal (upstream's `error.Qwen4RotaryTable`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4RotaryTable;

impl std::fmt::Display for Qwen4RotaryTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Qwen4RotaryTable")
    }
}

impl std::error::Error for Qwen4RotaryTable {}

/// Fill the table: three header words (0, 1, 1) then `rotary / 2` inverse
/// frequencies (upstream rotary_table.zig:4 fill).
pub fn fill(theta: f64, rotary: usize, out: &mut [f32]) -> Result<(), Qwen4RotaryTable> {
    if !theta.is_finite() || theta <= 0.0 || rotary % 2 != 0 || out.len() != 3 + rotary / 2 {
        return Err(Qwen4RotaryTable);
    }
    out[0] = 0.0;
    out[1] = 1.0;
    out[2] = 1.0;
    rope_freq::inverse_frequencies(theta, rotary, &mut out[3..]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The differing indices, word by word.
    fn differing(before: &[f32], after: &[f32]) -> Vec<usize> {
        before
            .iter()
            .zip(after)
            .enumerate()
            .filter(|(_, (o, w))| o.to_bits() != w.to_bits())
            .map(|(i, _)| i)
            .collect()
    }

    #[test]
    fn native_devices_consume_transformers_fp32_words_after_the_three_header_words() {
        // theta 1e4 over 64 (the native fixture: head 256, partial 0.25),
        // each step correctly rounded (upstream rotary_table.zig:64)
        let expected: [u32; 32] = [
            0x3f800000, 0x3f3ff911, 0x3f0ff59a, 0x3ed7e89b, 0x3ea1e89b, 0x3e72d423, 0x3e361887, 0x3e088d77,
            0x3dcccccd, 0x3d99940d, 0x3d6655c2, 0x3d2cba15, 0x3d0186e3, 0x3cc2434f, 0x3c91ad39, 0x3c5a7bf2,
            0x3c23d70a, 0x3bf5b9b0, 0x3bb8449c, 0x3b8a2e77, 0x3b4f3e38, 0x3b1b690d, 0x3ae91528, 0x3aaec98e,
            0x3a83126f, 0x3a44948c, 0x3a136a16, 0x39dd1725, 0x39a5cb60, 0x3978a815, 0x393a7753, 0x390bd472,
        ];
        let mut table = [0f32; 35];
        fill(10000.0, 64, &mut table).unwrap();
        for (i, (value, bits)) in table[3..].iter().zip(&expected).enumerate() {
            assert_eq!(*bits, value.to_bits(), "word {i}");
        }
        assert_eq!(table[..3], [0.0, 1.0, 1.0]);
        // the 32-wide table is every second word
        let mut half = [0f32; 19];
        fill(10000.0, 32, &mut half).unwrap();
        for (i, value) in half[3..].iter().enumerate() {
            assert_eq!(expected[2 * i], value.to_bits(), "half word {i}");
        }
        // disabled (rotary 0): the header alone
        let mut disabled = [0f32; 3];
        fill(10000.0, 0, &mut disabled).unwrap();
        assert_eq!(disabled, [0.0, 1.0, 1.0]);
        // a wrong length and a NaN theta refuse
        assert_eq!(fill(10000.0, 32, &mut table[..18]), Err(Qwen4RotaryTable));
        assert_eq!(fill(f64::NAN, 32, &mut table), Err(Qwen4RotaryTable));
    }

    #[test]
    fn ten_of_32_words_and_four_of_16_move_1_ulp_from_the_old_ones() {
        // upstream rotary_table.zig:91's test
        let moved: [&[usize]; 2] = [
            &[5, 9, 10, 12, 13, 15, 20, 27, 28, 29],
            &[5, 6, 10, 14],
        ];
        for (rotary, want) in [64usize, 32].into_iter().zip(moved) {
            let n = rotary / 2;
            // the replaced expression: f32(theta^(-2i / rotary)), a
            // negative f64 exponent and no reciprocal
            let before: Vec<f32> = (0..n)
                .map(|i| {
                    let e = -2.0 * i as f64 / rotary as f64;
                    10000f64.powf(e) as f32
                })
                .collect();
            let mut table = [0f32; 35];
            fill(10000.0, rotary, &mut table[..3 + n]).unwrap();
            let after = &table[3..3 + n];
            assert_eq!(differing(&before, after), want, "rotary {rotary}");
            for (o, w) in before.iter().zip(after) {
                assert!(o.to_bits().abs_diff(w.to_bits()) <= 1, "rotary {rotary}");
            }
        }
    }
}
