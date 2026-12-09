//! MLX affine words and tables as fp32, the way torch computes them: the
//! product rounded, then the sum, for widths 2 to 8.
//!
//! Port of `zig/src/core/quant/mlx.zig:210-284` (elements, reference, dequant,
//! hostOf).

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

/// A projection's stored words and tables with their width
/// (mlx.zig:82 Host).
#[derive(Clone, Debug)]
pub struct Host<'a> {
    pub words: Tensor<'a>,
    pub scales: Tensor<'a>,
    pub biases: Tensor<'a>,
    pub bits: u8,
    pub group: u16,
}

fn table64(dtype: DType, data: &[u8], i: usize) -> f64 {
    f64::from(convert::load(dtype, data, i))
}

/// Weights of a projection: its rows (a stack's leading dimensions folded)
/// by K (mlx.zig:210 elements).
pub fn elements(h: &Host<'_>) -> usize {
    let mut n_rows: usize = 1;
    for d in &h.words.shape[..h.words.shape.len() - 1] {
        n_rows *= d;
    }
    n_rows * h.scales.shape[h.scales.shape.len() - 1] * usize::from(h.group)
}

/// fp64 dequantization of every row of `h` (leading dimensions folded),
/// scale * code + bias, into `out` `[rows, K]` (mlx.zig:217 reference).
///
/// # Errors
/// The geometry's refusal, a non-table dtype, or a short output.
pub fn reference(h: &Host<'_>, out: &mut [f64]) -> Result<(), Error> {
    let dims = geometry::scalar_shape(
        &h.words,
        &h.scales,
        &h.biases,
        usize::from(h.bits),
        usize::from(h.group),
        h.words.shape.len() == 3,
    )
    .map_err(Error::Geometry)?;
    if !convert::table_dtype(h.scales.dtype) || !convert::table_dtype(h.biases.dtype) {
        return Err(unexpected());
    }
    let rank = h.words.shape.len();
    let mut n_rows: usize = 1;
    for d in &h.words.shape[..rank - 1] {
        n_rows *= d;
    }
    let groups = h.scales.shape[rank - 1];
    let k = groups * usize::from(h.group);
    let words_row = h.words.shape[rank - 1];
    if out.len() != dims.elements {
        return Err(unexpected());
    }
    let bits = usize::from(h.bits);
    let mask: u64 = (1u64 << bits) - 1;
    let word = |at: usize| -> u64 {
        u64::from(u32::from_le_bytes(
            h.words.data[4 * at..][..4].try_into().expect("4 bytes"),
        ))
    };
    for r in 0..n_rows {
        for c in 0..k {
            let bit = c * bits;
            let at = r * words_row + (bit >> 5);
            let lo = word(at);
            let hi: u64 = if (bit & 31) + bits > 32 {
                word(at + 1)
            } else {
                0
            };
            let code = ((lo | hi << 32) >> (bit & 31)) & mask;
            let g = r * groups + c / usize::from(h.group);
            out[r * k + c] = code as f64 * table64(h.scales.dtype, h.scales.data, g)
                + table64(h.biases.dtype, h.biases.data, g);
        }
    }
    Ok(())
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

    /// The Host over raw words and tables, as upstream's test helper does
    /// (mlx.zig:274 hostOf; the bytes are leaked for the walk).
    fn host_of(
        words: &[u32],
        scales: &[u16],
        biases: &[u16],
        rows_n: usize,
        bits: u8,
        group: u16,
    ) -> Host<'static> {
        let groups = scales.len() / rows_n;
        let word_bytes: &'static [u8] = Box::leak(
            words
                .iter()
                .flat_map(|w| w.to_ne_bytes())
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        );
        let scale_bytes: &'static [u8] = Box::leak(
            scales
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        );
        let bias_bytes: &'static [u8] = Box::leak(
            biases
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        );
        let word_shape: &'static [usize] =
            Box::leak(vec![rows_n, words.len() / rows_n].into_boxed_slice());
        let table_shape: &'static [usize] = Box::leak(vec![rows_n, groups].into_boxed_slice());
        Host {
            words: Tensor {
                dtype: DType::I32,
                shape: word_shape,
                data: word_bytes,
            },
            scales: Tensor {
                dtype: DType::BF16,
                shape: table_shape,
                data: scale_bytes,
            },
            biases: Tensor {
                dtype: DType::BF16,
                shape: table_shape,
                data: bias_bytes,
            },
            bits,
            group,
        }
    }

    /// Upstream's walk (mlx.zig:285): the reference unpacks low code first,
    /// across words for 3 bits.
    #[test]
    fn the_reference_unpacks_low_code_first_across_words() {
        let four = [0x76543210u32];
        let scale = [0x4000u16]; // bf16 2.0
        let bias = [0xBF80u16]; // bf16 -1.0
        let mut out4 = [0f64; 8];
        reference(&host_of(&four, &scale, &bias, 1, 4, 8), &mut out4).unwrap();
        assert_eq!(out4, [-1.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0]);
        // 32 codes of 3 bits: code i is i % 8, packed little-endian over three words
        let mut three = [0u32; 3];
        for i in 0..32usize {
            let bit = i * 3;
            let shifted = ((i % 8) as u64) << (bit & 31);
            three[bit >> 5] |= shifted as u32;
            if (bit & 31) + 3 > 32 {
                three[(bit >> 5) + 1] |= (shifted >> 32) as u32;
            }
        }
        let scale3 = [0x3F80u16]; // 1.0
        let bias3 = [0u16];
        let mut out3 = [0f64; 32];
        reference(&host_of(&three, &scale3, &bias3, 1, 3, 32), &mut out3).unwrap();
        for (i, v) in out3.iter().enumerate() {
            assert_eq!(*v, (i % 8) as f64, "i {i}");
        }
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
