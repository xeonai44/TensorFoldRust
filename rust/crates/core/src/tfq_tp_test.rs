//! TFQ3/TFQ4/TFQ5 tensor-parallel shard walks.
//!
//! Mirrors the four non-mixed walks of `zig/src/core/tfq_tp_test.zig`
//! (`:49`, `:71`, `:152`, `:208`); the mixed-rowblk fifth walk (`:249`)
//! lives in `tfq_tp_mixed.rs`. The PRNG is the port's SplitMix64
//! `test_rng::Rng` instead of `std.Random.DefaultPrng`, as in the other
//! TFQ5/TFQ4 parity walks; the assertions are parity properties over the
//! generated inputs, not frozen values.

use crate::exl3_format::{f64_of_f16_bits, f64_of_f16_rounded};
use crate::test_rng::Rng;
use crate::tfq_tp::{self, Range, TpError};
use crate::tfq_tp_shards::{
    compute_block_range, compute_even_range, slice_tfq3_col, slice_tfq3_row, slice_tfq4_col,
    slice_tfq4_row, slice_tfq5_col, slice_tfq5_row,
};
use crate::tfq4_format::{
    self, LUT_1024_BYTES, LUT_OFFSET, TABLE_KIND_TRUE_E8P1024, TABLES_1024_BYTES,
};
use crate::tfq5_format::{self, build_canonical_pwv5, validate_pwv5_tables};

/// Upstream: `tfq_tp_test.zig:49  test "TFQ TP: rejects non-128-divisible
/// shards and invalid TP configs"`.
#[test]
fn rejects_non_128_divisible_shards_and_invalid_tp_configs() {
    assert_eq!(compute_even_range(512, 0, 0), Err(TpError::InvalidTpConfig));
    assert_eq!(compute_even_range(512, 2, 2), Err(TpError::InvalidTpConfig));
    assert_eq!(
        compute_even_range(300, 2, 0),
        Err(TpError::InvalidMatrixGeometry)
    );
    assert_eq!(
        compute_even_range(256, 4, 0),
        Err(TpError::UnalignedTpShard)
    );
    assert_eq!(
        compute_even_range(384, 2, 0),
        Err(TpError::UnalignedTpShard)
    );
    assert_eq!(
        tfq_tp::validate_aligned_slice(512, 64, 128),
        Err(TpError::UnalignedTpShard)
    );
    assert_eq!(
        tfq_tp::validate_aligned_slice(512, 0, 192),
        Err(TpError::UnalignedTpShard)
    );
    assert_eq!(
        compute_block_range(256, 4, 0),
        Err(TpError::UnalignedTpShard)
    );
    assert_eq!(
        tfq_tp::compute_expert_range(6, 4, 0),
        Err(TpError::UnalignedTpShard)
    );

    let b0 = compute_block_range(512 + 128, 4, 0).unwrap();
    let b1 = compute_block_range(512 + 128, 4, 1).unwrap();
    let b2 = compute_block_range(512 + 128, 4, 2).unwrap();
    let b3 = compute_block_range(512 + 128, 4, 3).unwrap();
    assert_eq!(b0.count, 256);
    assert_eq!(b1.count, 128);
    assert_eq!(b2.count, 128);
    assert_eq!(b3.count, 128);
    assert_eq!(b3.end(), 640);
}

/// Upstream: `tfq_tp_test.zig:71  test "TFQ5 TP: TP=2 and TP=4 Col-TP and
/// Row-TP match full matrix bit-for-bit with su/sv"`.
#[test]
fn tfq5_tp2_and_tp4_col_and_row_match_full_matrix_bit_for_bit_with_su_sv() {
    let pw = validate_pwv5_tables(&build_canonical_pwv5()).unwrap();
    let (r, c) = (512u32, 512u32);
    let rate_x2 = 6u32;
    let n_words = tfq5_format::tensor_u32_words(r, c, rate_x2).unwrap() as usize;
    let n_scales = tfq5_format::mat_scales(r, c) as usize;

    let mut rng = Rng::new(0x7470_3535);
    let words: Vec<u32> = (0..n_words).map(|_| rng.less_than(u32::MAX)).collect();
    let scales: Vec<u16> = (0..n_scales)
        .map(|_| f64_of_f16_rounded(0.05 + rng.float() * 0.2))
        .collect();
    let su: Vec<u16> = (0..c)
        .map(|_| f64_of_f16_rounded(0.5 + rng.float()))
        .collect();
    let sv: Vec<u16> = (0..r)
        .map(|_| f64_of_f16_rounded(0.5 + rng.float()))
        .collect();
    let x: Vec<f32> = (0..c).map(|_| rng.float32() * 2.0 - 1.0).collect();

    let mut full_w = vec![0f64; r as usize * c as usize];
    tfq5_format::dequantize_matrix(
        &words,
        &scales,
        r,
        c,
        rate_x2,
        &pw.lut_fp16,
        Some(&su),
        Some(&sv),
        &mut full_w,
    )
    .unwrap();
    let mut full_y = vec![0f64; r as usize];
    tfq5_format::matvec_ref(
        &words,
        &scales,
        r,
        c,
        rate_x2,
        &pw.lut_fp16,
        Some(&su),
        Some(&sv),
        &x,
        &mut full_y,
    )
    .unwrap();

    for world in [2u32, 4] {
        let mut recon_col = vec![0f64; r as usize * c as usize];
        for rank in 0..world {
            let rr = compute_even_range(r, world, rank).unwrap();
            let shard =
                slice_tfq5_col(&words, &scales, Some(&su), Some(&sv), r, c, rate_x2, rr).unwrap();
            let mut part = vec![0f64; shard.r as usize * shard.c as usize];
            tfq5_format::dequantize_matrix(
                &shard.words,
                &shard.scales,
                shard.r,
                shard.c,
                rate_x2,
                &pw.lut_fp16,
                shard.su.as_deref(),
                shard.sv.as_deref(),
                &mut part,
            )
            .unwrap();
            let dst = rr.start as usize * c as usize;
            recon_col[dst..dst + part.len()].copy_from_slice(&part);
        }
        assert_eq!(full_w, recon_col);

        let mut recon_row = vec![0f64; r as usize * c as usize];
        let mut y_sum = vec![0f64; r as usize];
        for rank in 0..world {
            let cr = compute_even_range(c, world, rank).unwrap();
            let shard =
                slice_tfq5_row(&words, &scales, Some(&su), Some(&sv), r, c, rate_x2, cr).unwrap();
            let mut part = vec![0f64; shard.r as usize * shard.c as usize];
            tfq5_format::dequantize_matrix(
                &shard.words,
                &shard.scales,
                shard.r,
                shard.c,
                rate_x2,
                &pw.lut_fp16,
                shard.su.as_deref(),
                shard.sv.as_deref(),
                &mut part,
            )
            .unwrap();
            for row in 0..r as usize {
                let src = row * cr.count as usize;
                let dst = row * c as usize + cr.start as usize;
                recon_row[dst..dst + cr.count as usize]
                    .copy_from_slice(&part[src..src + cr.count as usize]);
            }
            let mut y_part = vec![0f64; r as usize];
            tfq5_format::matvec_ref(
                &shard.words,
                &shard.scales,
                shard.r,
                shard.c,
                rate_x2,
                &pw.lut_fp16,
                shard.su.as_deref(),
                shard.sv.as_deref(),
                &x[cr.start as usize..][..cr.count as usize],
                &mut y_part,
            )
            .unwrap();
            for row in 0..r as usize {
                y_sum[row] += y_part[row];
            }
        }
        assert_eq!(full_w, recon_row);
        for row in 0..r as usize {
            assert!(
                (full_y[row] - y_sum[row]).abs() <= 1e-11,
                "row {row}: {} vs {}",
                full_y[row],
                y_sum[row]
            );
        }
    }
}

fn tfq_sgn(seed: u32, idx: u32) -> f64 {
    let h = (seed ^ idx).wrapping_mul(2_654_435_761);
    if ((h >> 31) & 1) != 0 { -1.0 } else { 1.0 }
}

#[allow(clippy::too_many_arguments)]
fn dequant_tfq4(
    words: &[u32],
    scales: &[u16],
    r: u32,
    c: u32,
    b_bits: u32,
    r_sign_off: u32,
    k_sign_off: u32,
    lut: &[u16],
    out_w: &mut [f64],
) {
    let nbr = r as usize / 128;
    let nbc = c as usize / 128;
    let blk_w: usize = if b_bits == 225 { 9 } else { 8 };
    let mut blk = [0f64; 128 * 128];
    for br in 0..nbr {
        for bc in 0..nbc {
            let sc = f64_of_f16_bits(scales[br * nbc + bc]);
            for lr in 0..128 {
                let row = br * 128 + lr;
                let off = (row * nbc + bc) * blk_w;
                let row_out: &mut [f64; 128] =
                    (&mut blk[lr * 128..lr * 128 + 128]).try_into().unwrap();
                tfq4_format::decode_row_block128(
                    &words[off..][..blk_w],
                    b_bits,
                    TABLE_KIND_TRUE_E8P1024,
                    lut,
                    sc,
                    row_out,
                );
            }
            tfq5_format::fwht128_2d(&mut blk);
            for lr in 0..128 {
                let gr = (br * 128 + lr) as u32 + r_sign_off;
                let sr = tfq_sgn(0x9E37_79B9, gr);
                let row_off = (br * 128 + lr) * c as usize + bc * 128;
                for lc in 0..128 {
                    let gk = (bc * 128 + lc) as u32 + k_sign_off;
                    out_w[row_off + lc] = blk[lr * 128 + lc] * sr * tfq_sgn(0x1234_5678, gk);
                }
            }
        }
    }
}

/// Upstream: `tfq_tp_test.zig:152  test "TFQ4 TP: TP=2 and TP=4 Col-TP and
/// Row-TP match full matrix bit-for-bit"`.
#[test]
fn tfq4_tp2_and_tp4_col_and_row_match_full_matrix_bit_for_bit() {
    let mut tbl = [0u8; TABLES_1024_BYTES];
    tfq4_format::fill_true_e8p_tables(&mut tbl, TABLE_KIND_TRUE_E8P1024).unwrap();
    let lut: Vec<u16> = tbl[LUT_OFFSET..LUT_OFFSET + LUT_1024_BYTES]
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();

    let (r, c) = (512u32, 512u32);
    let mut rng = Rng::new(0x7470_3434);

    for b_bits in [2u32, 225] {
        let n_words = tfq4_format::tfq4_mat_words(r, c, b_bits).unwrap() as usize;
        let n_scales = tfq4_format::mat_scales(r, c) as usize;
        let words: Vec<u32> = (0..n_words).map(|_| rng.less_than(u32::MAX)).collect();
        let scales: Vec<u16> = (0..n_scales)
            .map(|_| f64_of_f16_rounded(0.05 + rng.float() * 0.2))
            .collect();

        let mut full_w = vec![0f64; r as usize * c as usize];
        dequant_tfq4(&words, &scales, r, c, b_bits, 0, 0, &lut, &mut full_w);

        for world in [2u32, 4] {
            let mut recon_col = vec![0f64; full_w.len()];
            let mut recon_row = vec![0f64; full_w.len()];
            for rk in 0..world {
                let rr = compute_even_range(r, world, rk).unwrap();
                let cs = slice_tfq4_col(&words, &scales, r, c, b_bits, rr).unwrap();
                let mut p_col = vec![0f64; cs.r as usize * cs.c as usize];
                dequant_tfq4(
                    &cs.words,
                    &cs.scales,
                    cs.r,
                    cs.c,
                    b_bits,
                    cs.r_sign_off,
                    cs.k_sign_off,
                    &lut,
                    &mut p_col,
                );
                let dst = rr.start as usize * c as usize;
                recon_col[dst..dst + p_col.len()].copy_from_slice(&p_col);

                let cr = compute_even_range(c, world, rk).unwrap();
                let rs = slice_tfq4_row(&words, &scales, r, c, b_bits, cr).unwrap();
                let mut p_row = vec![0f64; rs.r as usize * rs.c as usize];
                dequant_tfq4(
                    &rs.words,
                    &rs.scales,
                    rs.r,
                    rs.c,
                    b_bits,
                    rs.r_sign_off,
                    rs.k_sign_off,
                    &lut,
                    &mut p_row,
                );
                for row in 0..r as usize {
                    let src = row * rs.c as usize;
                    let dst = row * c as usize + cr.start as usize;
                    recon_row[dst..dst + cr.count as usize]
                        .copy_from_slice(&p_row[src..src + cr.count as usize]);
                }
            }
            assert_eq!(full_w, recon_col);
            assert_eq!(full_w, recon_row);
        }
    }
}

/// Upstream: `tfq_tp_test.zig:208  test "TFQ3 TP: TP=2 and TP=4 Col-TP and
/// Row-TP preserve words, scales, and predecessor state"`.
#[test]
fn tfq3_tp2_and_tp4_col_and_row_preserve_words_scales_and_predecessor_state() {
    let (r, c) = (512u32, 512u32);
    let b_bits = 4u32;
    let nbc = c as usize / 128;
    let nrb = r as usize / 16;
    let blk_w = b_bits as usize * 2 * 32;
    let words: Vec<u32> = (0..nrb * nbc * blk_w)
        .map(|i| (i as u32).wrapping_mul(2_654_435_761).wrapping_add(17))
        .collect();
    let scales: Vec<u16> = (0..(r as usize / 128) * nbc)
        .map(|i| 0x3c00u16 + (i & 0x1f) as u16)
        .collect();

    for world in [2u32, 4] {
        for rk in 0..world {
            let cr = compute_even_range(c, world, rk).unwrap();
            let rs = slice_tfq3_row(&words, &scales, r, c, b_bits, cr).unwrap();
            let expected_lead: usize = if rk == 0 { 0 } else { 1 };
            assert_eq!(rs.bc_lead as usize, expected_lead);
            assert_eq!(rs.k_sign_off, cr.start);
            let bc0 = cr.block_start() as usize;
            let nc_blk = cr.block_count() as usize;
            let stored_bc = nc_blk + expected_lead;
            for rb in 0..nrb {
                let dst_first = (rb * stored_bc + expected_lead) * blk_w;
                let src_first = (rb * nbc + bc0) * blk_w;
                assert_eq!(
                    rs.words[dst_first..][..nc_blk * blk_w],
                    words[src_first..][..nc_blk * blk_w]
                );
                if expected_lead == 1 {
                    let dst_prev = (rb * stored_bc) * blk_w;
                    let src_prev = (rb * nbc + (bc0 - 1)) * blk_w;
                    assert_eq!(rs.words[dst_prev..][..blk_w], words[src_prev..][..blk_w]);
                }
            }
        }
    }
}

/// Port-added: the non-mixed shard builders refuse bad widths, unaligned
/// slices and short planes, and the untested TFQ3 Col-TP builder copies the
/// row-block span exactly.
#[test]
fn non_mixed_shard_builders_refuse_bad_inputs_and_tfq3_col_copies_span() {
    let words = vec![0u32; 64];
    let scales = vec![0u16; 16];
    let aligned = Range {
        start: 0,
        count: 128,
    };
    assert_eq!(
        slice_tfq5_col(&words, &scales, None, None, 256, 256, 6, aligned).map(|_| ()),
        Err(TpError::InvalidMatrixGeometry)
    );
    assert_eq!(
        slice_tfq5_row(&words, &scales, None, None, 256, 256, 2, aligned).map(|_| ()),
        Err(TpError::InvalidTfqBits)
    );
    assert_eq!(
        slice_tfq4_col(&words, &scales, 256, 256, 3, aligned).map(|_| ()),
        Err(TpError::InvalidTfqBits)
    );
    assert_eq!(
        slice_tfq4_row(&words, &scales, 256, 256, 2, aligned).map(|_| ()),
        Err(TpError::InvalidMatrixGeometry)
    );
    assert_eq!(
        slice_tfq3_col(&words, &scales, 256, 256, 2, aligned).map(|_| ()),
        Err(TpError::InvalidTfqBits)
    );
    assert_eq!(
        slice_tfq3_row(&words, &scales, 256, 256, 6, aligned).map(|_| ()),
        Err(TpError::InvalidTfqBits)
    );
    assert_eq!(
        slice_tfq3_row(
            &words,
            &scales,
            256,
            256,
            4,
            Range {
                start: 64,
                count: 128
            }
        )
        .map(|_| ()),
        Err(TpError::UnalignedTpShard)
    );

    let r = 256u32;
    let c = 512u32;
    let nbc = c as usize / 128;
    let rb_w = nbc * 4 * 2 * 32;
    let words: Vec<u32> = (0..(r as usize / 16) * rb_w).map(|i| i as u32).collect();
    let scales: Vec<u16> = (0..(r as usize / 128) * nbc).map(|i| i as u16).collect();
    let col = Range {
        start: 0,
        count: 128,
    };
    let shard = slice_tfq3_col(&words, &scales, r, c, 4, col).unwrap();
    assert_eq!((shard.r, shard.c), (128, 512));
    assert_eq!((shard.bc_lead, shard.r_sign_off), (0, 0));
    assert_eq!(shard.words, words[..rb_w * 8]);
    assert_eq!(shard.scales, scales[..4]);
}
