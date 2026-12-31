//! Every cut of an MLX affine projection dequantizes to the same bits as the
//! uncut rows and columns it covers.
//!
//! Port of `zig/src/core/quant/exact_test.zig` (70 lines, 1 walk).

use super::mlx_dequant::{self, Host};
use super::slice::{Rank, Span};
use crate::affine4_host as ref4;
use tensorfold_safetensors::{DType, Tensor};

const N: usize = 8;
const K: usize = 512;
const GROUPS: usize = K / ref4::GROUP;

/// The cut's values, row-major, by the reference dequantizer
/// (exact_test.zig:17 values). A cut's bytes are copied into typed arrays
/// (exact_test.zig:24 aligned).
fn values(h: &Host<'_>) -> Vec<f32> {
    let len = h.words.shape[0] * h.scales.shape[1] * usize::from(h.group);
    let words: Vec<u32> = h
        .words
        .data
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let scales: Vec<u16> = h
        .scales
        .data
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let biases: Vec<u16> = h
        .biases
        .data
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut out = vec![0f32; len];
    ref4::dequantize(&words, &scales, &biases, &mut out);
    out
}

/// A cut's values compared bit for bit against the uncut projection
/// (exact_test.zig:30 expectCut).
fn expect_cut(full: &[f32], cut: &[f32], rows: &[usize], col0: usize, cols: usize) {
    assert_eq!(rows.len() * cols, cut.len());
    for (r, &row) in rows.iter().enumerate() {
        for c in 0..cols {
            let want = full[row * K + col0 + c].to_bits();
            let got = cut[r * cols + c].to_bits();
            assert_eq!(want, got, "row {row} col {}", col0 + c);
        }
    }
}

/// Upstream: `exact_test.zig:39  test "row spans, rank column groups and K
/// halves keep every dequantized bit"`.
#[test]
fn row_spans_rank_column_groups_and_k_halves_keep_every_dequantized_bit() {
    // deterministic stand-in for Zig's DefaultPrng (the walk compares the
    // cuts against the uncut projection, never stored golden values)
    let mut state = 0x7f0du64;
    let x: Vec<f32> = (0..N * K)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / 16_777_216.0 - 0.5) * 0.1
        })
        .collect();
    let mut words = vec![0u32; N * K / 8];
    let mut scales = vec![0u16; N * GROUPS];
    let mut biases = vec![0u16; N * GROUPS];
    ref4::quantize(&x, &mut words, &mut scales, &mut biases);
    let word_bytes: &'static [u8] = Box::leak(
        words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>()
            .into_boxed_slice(),
    );
    let scale_bytes: &'static [u8] = Box::leak(
        scales
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
            .into_boxed_slice(),
    );
    let bias_bytes: &'static [u8] = Box::leak(
        biases
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
            .into_boxed_slice(),
    );
    let word_shape = [N, K / 8];
    let table_shape = [N, GROUPS];
    let h = Host {
        words: Tensor {
            dtype: DType::I32,
            shape: &word_shape,
            data: word_bytes,
        },
        scales: Tensor {
            dtype: DType::BF16,
            shape: &table_shape,
            data: scale_bytes,
        },
        biases: Tensor {
            dtype: DType::BF16,
            shape: &table_shape,
            data: bias_bytes,
        },
        bits: 4,
        group: ref4::GROUP as u16,
    };
    let full = values(&h);
    let all = [0, 1, 2, 3, 4, 5, 6, 7];

    let spans = [Span { from: 1, to: 3 }, Span { from: 5, to: 8 }];
    let cut = mlx_dequant::slice_rows(&h, &spans).unwrap();
    expect_cut(&full, &values(&cut), &[1, 2, 5, 6, 7], 0, K);

    for world in [1usize, 2, 4, 8] {
        for rank in 0..world {
            let cut = mlx_dequant::slice_cols(&h, Rank { rank, world }, "exact").unwrap();
            expect_cut(&full, &values(&cut), &all, rank * K / world, K / world);
        }
    }

    let pair = mlx_dequant::halves(&h).unwrap();
    for (i, half) in pair.iter().enumerate() {
        expect_cut(&full, &values(half), &all, i * K / 2, K / 2);
    }
}
