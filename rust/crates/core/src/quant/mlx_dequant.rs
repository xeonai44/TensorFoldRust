//! MLX affine words and tables as fp32, the way torch computes them: the
//! product rounded, then the sum, for widths 2 to 8.
//!
//! Port of `zig/src/core/quant/mlx.zig:239-273` (dequant).

use super::convert;
use super::mlx_geometry as geometry;
use super::types::{self, Tensor};
use tensorfold_safetensors::DType;

/// The dequant's refusals (upstream's inferred set).
#[derive(Debug, PartialEq)]
pub enum Error {
    Tensor(types::Error),
    Geometry(geometry::Error),
    UnsupportedQuantization,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Tensor(e) => e.fmt(f),
            Error::Geometry(e) => e.fmt(f),
            Error::UnsupportedQuantization => f.write_str("UnsupportedQuantization"),
        }
    }
}

impl std::error::Error for Error {}

fn unexpected() -> Error {
    Error::Tensor(types::Error::UnexpectedTensor)
}

/// MLX affine words and tables as fp32 `[R, K]`, widths 2 to 8
/// (mlx.zig:240 dequant). The scale and bias are read at their own dtype, and
/// the code is multiplied then added (two roundings, as torch does).
///
/// # Errors
/// The tensor checks' (`UnexpectedTensor`), the geometry's, or an
/// unsupported bit width.
pub fn dequant(
    words: &Tensor<'_>,
    scale: &Tensor<'_>,
    bias: &Tensor<'_>,
    group: usize,
) -> Result<Vec<f32>, Error> {
    if words.shape.len() != 2
        || scale.shape.len() != 2
        || bias.shape.len() != 2
        || scale.shape[..2] != bias.shape[..2]
    {
        return Err(unexpected());
    }
    if words.dtype != DType::U32 && words.dtype != DType::I32 {
        return Err(unexpected());
    }
    if !convert::is_float(scale.dtype)
        || scale.dtype == DType::F64
        || !convert::is_float(bias.dtype)
        || bias.dtype == DType::F64
    {
        return Err(unexpected());
    }
    let n_rows = words.shape[0];
    let k = geometry::product(scale.shape[1], group).map_err(Error::Geometry)?;
    let packed_bits = geometry::product(32, words.shape[1]).map_err(Error::Geometry)?;
    if k == 0 {
        return Err(unexpected());
    }
    let bits = packed_bits / k;
    if !(2..=8).contains(&bits) {
        return Err(Error::UnsupportedQuantization);
    }
    let dims =
        geometry::scalar_shape(words, scale, bias, bits, group, false).map_err(Error::Geometry)?;
    let row_words = words.shape[1];
    let mask: u64 = (1u64 << bits) - 1;
    let word = |at: usize| -> u64 {
        u64::from(u32::from_le_bytes(
            words.data[4 * at..][..4].try_into().expect("4 bytes"),
        ))
    };
    let mut out = vec![0f32; dims.elements];
    for r in 0..n_rows {
        for c in 0..k {
            // a code may run into the next word (3, 5, 6 and 7 bits): read the pair
            let bit = c * bits;
            let at = r * row_words + (bit >> 5);
            let lo = word(at);
            let hi: u64 = if (bit & 31) + bits > 32 {
                word(at + 1)
            } else {
                0
            };
            let code = ((lo | hi << 32) >> (bit & 31)) & mask;
            let g = r * scale.shape[1] + c / group;
            let s = convert::load(scale.dtype, scale.data, g);
            let b = convert::load(bias.dtype, bias.data, g);
            // torch multiplies, then adds: two roundings
            out[r * k + c] = code as f32 * s + b;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor<'a>(dtype: DType, shape: &'a [usize], data: &'a [u8]) -> Tensor<'a> {
        Tensor { dtype, shape, data }
    }

    /// Upstream's walk (mlx.zig:307): 4-bit words unpack low nibble first.
    #[test]
    fn dequant_unpacks_four_bit_words_low_nibble_first() {
        let words = 0x76543210u32.to_le_bytes();
        let scale = 0x4000u16.to_le_bytes(); // bf16 2.0
        let bias = 0xBF80u16.to_le_bytes(); // bf16 -1.0
        let out = dequant(
            &tensor(DType::U32, &[1, 1], &words),
            &tensor(DType::BF16, &[1, 1], &scale),
            &tensor(DType::BF16, &[1, 1], &bias),
            8,
        )
        .unwrap();
        assert_eq!(out, [-1.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0]);
    }

    /// Upstream's walk (mlx.zig:318): 3- and 6-bit codes across words.
    #[test]
    fn dequant_reads_three_and_six_bit_codes_across_words() {
        for bits in [3usize, 6] {
            // one row of 32 codes, code i = i % 2^bits, packed little-endian
            let mut words = vec![0u32; bits];
            for i in 0..32usize {
                let bit = i * bits;
                let v: u64 = (i % (1 << bits)) as u64;
                let shifted = v << (bit & 31);
                words[bit >> 5] |= shifted as u32;
                if (bit & 31) + bits > 32 {
                    words[(bit >> 5) + 1] |= (shifted >> 32) as u32;
                }
            }
            let word_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let word_bytes: &'static [u8] = Box::leak(word_bytes.into_boxed_slice());
            let scale = 0x4000u16.to_le_bytes(); // 2.0
            let bias = 0xBF80u16.to_le_bytes(); // -1.0
            let out = dequant(
                &tensor(DType::U32, &[1, bits], word_bytes),
                &tensor(DType::BF16, &[1, 1], &scale),
                &tensor(DType::BF16, &[1, 1], &bias),
                32,
            )
            .unwrap();
            for (i, x) in out.iter().enumerate() {
                assert_eq!(
                    *x,
                    (i % (1 << bits)) as f32 * 2.0 - 1.0,
                    "bits {bits} i {i}"
                );
            }
        }
    }
}
