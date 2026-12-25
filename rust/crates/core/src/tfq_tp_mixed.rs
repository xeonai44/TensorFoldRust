//! Shared 128-aligned Tensor Parallel (`Col-TP` and `Row-TP`) sharding for
//! mixed-rowblk (`FLAG_PER_ROWBLK_RATE`) TFQ5.
//!
//! Port of `zig/src/core/tfq_tp_mixed.zig` (190 lines): the span calculation
//! and the two materializing slices, reusing `tfq_tp`'s range validation and
//! `tfq5_mixed`'s exact layout check.

use crate::tfq5_mixed;
use crate::tfq_tp::{self, Range, Tfq5ColSpan};

pub use crate::tfq_tp::TpError as Error;
pub const BLOCK_ALIGN: u32 = tfq_tp::BLOCK_ALIGN;

/// An owned mixed-rowblk TP shard (tfq_tp_mixed.zig:10 Tfq5MixedShard).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tfq5MixedShard {
    pub r: u32,
    pub c: u32,
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
    pub rowblk_rates: Vec<u8>,
    pub rowblk_word_offs: Vec<u64>,
    pub su: Option<Vec<u16>>,
    pub sv: Option<Vec<u16>>,
}

/// Zero-copy Col-TP span for a mixed-rowblk TFQ5 `[r, c]` matrix sliced to
/// output rows `row_range` (tfq_tp_mixed.zig:32 colSpanTfq5Mixed).
///
/// # Errors
/// [`Error::InvalidMatrixGeometry`] for a bad matrix geometry, a short rate
/// table/offset table or offsets running backwards; [`Error::UnalignedTpShard`]
/// from the slice validation.
pub fn col_span_tfq5_mixed(
    r: u32,
    c: u32,
    rowblk_rates: &[u8],
    rowblk_word_offs: &[u64],
    row_range: Range,
) -> Result<Tfq5ColSpan, Error> {
    let rr = tfq_tp::validate_aligned_slice(r, row_range.start, row_range.count)?;
    if c == 0 || c % BLOCK_ALIGN != 0 {
        return Err(Error::InvalidMatrixGeometry);
    }
    let nbr = r as usize / BLOCK_ALIGN as usize;
    let nbc = c as usize / BLOCK_ALIGN as usize;
    if rowblk_rates.len() < nbr || rowblk_word_offs.len() < nbr + 1 {
        return Err(Error::InvalidMatrixGeometry);
    }
    let br0 = rr.block_start() as usize;
    let br1 = br0 + rr.block_count() as usize;
    let w0 = usize::try_from(rowblk_word_offs[br0])
        .map_err(|_| Error::InvalidMatrixGeometry)?;
    let w1 = usize::try_from(rowblk_word_offs[br1])
        .map_err(|_| Error::InvalidMatrixGeometry)?;
    if w1 < w0 {
        return Err(Error::InvalidMatrixGeometry);
    }
    Ok(Tfq5ColSpan {
        word_off: w0,
        word_count: w1 - w0,
        sc_off: br0 * nbc,
        sc_count: (br1 - br0) * nbc,
        sv_off: rr.start,
        r: rr.count,
        c,
    })
}

/// Materializes a Col-TP slice (`[row_range, 0..c)`) of a mixed-rowblk TFQ5
/// matrix, rebasing `rowblk_word_offs` (tfq_tp_mixed.zig:61
/// sliceTfq5ColMixed).
///
/// # Errors
/// [`Error::InvalidMatrixGeometry`] for a bad mixed layout, bad row range or
/// short words/scales/su/sv; [`Error::UnalignedTpShard`] from the row slice.
#[allow(clippy::too_many_arguments)]
pub fn slice_tfq5_col_mixed(
    words: &[u32],
    scales: &[u16],
    rowblk_rates: &[u8],
    rowblk_word_offs: &[u64],
    su: Option<&[u16]>,
    sv: Option<&[u16]>,
    r: u32,
    c: u32,
    row_range: Range,
) -> Result<Tfq5MixedShard, Error> {
    tfq5_mixed::check_mixed_layout(r, c, rowblk_rates, rowblk_word_offs, words.len())
        .map_err(|_| Error::InvalidMatrixGeometry)?;
    let span = col_span_tfq5_mixed(r, c, rowblk_rates, rowblk_word_offs, row_range)?;
    if words.len() < span.word_off + span.word_count
        || scales.len() < span.sc_off + span.sc_count
    {
        return Err(Error::InvalidMatrixGeometry);
    }
    let br0 = row_range.block_start() as usize;
    let nr_blk = row_range.block_count() as usize;

    let out_w = words[span.word_off..span.word_off + span.word_count].to_vec();
    let out_sc = scales[span.sc_off..span.sc_off + span.sc_count].to_vec();
    let out_rates = rowblk_rates[br0..br0 + nr_blk].to_vec();
    let base_w = rowblk_word_offs[br0];
    let mut out_offs = Vec::with_capacity(nr_blk + 1);
    for i in 0..=nr_blk {
        out_offs.push(rowblk_word_offs[br0 + i] - base_w);
    }

    let out_su = match su {
        Some(s) => {
            if s.len() < c as usize {
                return Err(Error::InvalidMatrixGeometry);
            }
            Some(s[..c as usize].to_vec())
        }
        None => None,
    };
    let out_sv = match sv {
        Some(s) => {
            if s.len() < r as usize {
                return Err(Error::InvalidMatrixGeometry);
            }
            Some(s[span.sv_off as usize..][..span.r as usize].to_vec())
        }
        None => None,
    };
    Ok(Tfq5MixedShard {
        r: span.r,
        c: span.c,
        words: out_w,
        scales: out_sc,
        rowblk_rates: out_rates,
        rowblk_word_offs: out_offs,
        su: out_su,
        sv: out_sv,
    })
}

/// Materializes a Row-TP slice (`[0..r, col_range)`) of a mixed-rowblk TFQ5
/// matrix, repacking per-rowblk offsets (tfq_tp_mixed.zig:123
/// sliceTfq5RowMixed).
///
/// # Errors
/// [`Error::InvalidMatrixGeometry`] for a bad mixed layout, a short
/// scale/word/su/sv plane or an unrepresentable word offset;
/// [`Error::UnalignedTpShard`] from the column slice validation.
#[allow(clippy::too_many_arguments)]
pub fn slice_tfq5_row_mixed(
    words: &[u32],
    scales: &[u16],
    rowblk_rates: &[u8],
    rowblk_word_offs: &[u64],
    su: Option<&[u16]>,
    sv: Option<&[u16]>,
    r: u32,
    c: u32,
    col_range: Range,
) -> Result<Tfq5MixedShard, Error> {
    tfq5_mixed::check_mixed_layout(r, c, rowblk_rates, rowblk_word_offs, words.len())
        .map_err(|_| Error::InvalidMatrixGeometry)?;
    let cr = tfq_tp::validate_aligned_slice(c, col_range.start, col_range.count)?;
    let nbr = r as usize / BLOCK_ALIGN as usize;
    let nbc = c as usize / BLOCK_ALIGN as usize;
    let bc0 = cr.block_start() as usize;
    let nc_blk = cr.block_count() as usize;
    if scales.len() < nbr * nbc {
        return Err(Error::InvalidMatrixGeometry);
    }

    let out_rates = rowblk_rates[..nbr].to_vec();
    let mut out_offs = Vec::with_capacity(nbr + 1);
    out_offs.push(0u64);
    for br in 0..nbr {
        out_offs.push(
            out_offs[br] + (nc_blk as u64) * 256 * u64::from(out_rates[br]),
        );
    }
    let word_len = usize::try_from(out_offs[nbr])
        .map_err(|_| Error::InvalidMatrixGeometry)?;
    let mut out_w = vec![0u32; word_len];
    let mut out_sc = vec![0u16; nbr * nc_blk];
    for br in 0..nbr {
        let bw = out_rates[br] as usize * 256;
        let dst_sc = br * nc_blk;
        let src_sc = br * nbc + bc0;
        out_sc[dst_sc..dst_sc + nc_blk]
            .copy_from_slice(&scales[src_sc..src_sc + nc_blk]);
        let dst_w = usize::try_from(out_offs[br])
            .map_err(|_| Error::InvalidMatrixGeometry)?;
        let src_w = rowblk_word_offs[br] as usize + bc0 * bw;
        let span = nc_blk * bw;
        out_w[dst_w..dst_w + span].copy_from_slice(&words[src_w..src_w + span]);
    }

    let out_su = match su {
        Some(s) => {
            if s.len() < c as usize {
                return Err(Error::InvalidMatrixGeometry);
            }
            Some(s[cr.start as usize..][..cr.count as usize].to_vec())
        }
        None => None,
    };
    let out_sv = match sv {
        Some(s) => {
            if s.len() < r as usize {
                return Err(Error::InvalidMatrixGeometry);
            }
            Some(s[..r as usize].to_vec())
        }
        None => None,
    };
    Ok(Tfq5MixedShard {
        r,
        c: cr.count,
        words: out_w,
        scales: out_sc,
        rowblk_rates: out_rates,
        rowblk_word_offs: out_offs,
        su: out_su,
        sv: out_sv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3_format::f64_of_f16_rounded;
    use crate::test_rng::Rng;
    use crate::tfq5_format::{build_canonical_pwv5, mat_scales, validate_pwv5_tables};
    use crate::tfq5_mixed::{dequantize_mixed, pack_rowblk_meta};

    fn offsets_from_table(table: &[u8], nbr: usize) -> Vec<u64> {
        table[table.len() - (nbr + 1) * 8..]
            .chunks_exact(8)
            .map(|p| u64::from_le_bytes(p.try_into().unwrap()))
            .collect()
    }

    /// Upstream: `tfq_tp_test.zig:249  test "TFQ5 TP: mixed-rowblk
    /// FLAG_PER_ROWBLK_RATE Col-TP and Row-TP match full matrix bit-for-bit"`.
    #[test]
    fn mixed_rowblk_col_and_row_tp_match_full_matrix_bit_for_bit() {
        let pw = validate_pwv5_tables(&build_canonical_pwv5()).unwrap();
        let (r, c) = (512u32, 512u32);
        let rates = [3u8, 5, 7, 10];
        let table = pack_rowblk_meta(&rates, c).unwrap();
        let offs = offsets_from_table(&table, 4);
        let n_words = offs[4] as usize;
        let n_scales = mat_scales(r, c) as usize;

        let mut rng = Rng::new(0x7470_3555);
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

        let mut full_w = vec![0f64; r as usize * c as usize];
        dequantize_mixed(
            &words,
            &scales,
            r,
            c,
            &rates,
            &offs,
            &pw.lut_fp16,
            Some(&su),
            Some(&sv),
            &mut full_w,
        )
        .unwrap();

        for world in [2u32, 4] {
            let per = r / world;
            let mut recon_col = vec![0f64; r as usize * c as usize];
            let mut recon_row = vec![0f64; r as usize * c as usize];
            for rank in 0..world {
                let rr = Range {
                    start: rank * per,
                    count: per,
                };
                let cs = slice_tfq5_col_mixed(
                    &words,
                    &scales,
                    &rates,
                    &offs,
                    Some(&su),
                    Some(&sv),
                    r,
                    c,
                    rr,
                )
                .unwrap();
                let mut part = vec![0f64; cs.r as usize * cs.c as usize];
                dequantize_mixed(
                    &cs.words,
                    &cs.scales,
                    cs.r,
                    cs.c,
                    &cs.rowblk_rates,
                    &cs.rowblk_word_offs,
                    &pw.lut_fp16,
                    cs.su.as_deref(),
                    cs.sv.as_deref(),
                    &mut part,
                )
                .unwrap();
                let dst = rr.start as usize * c as usize;
                recon_col[dst..dst + part.len()].copy_from_slice(&part);

                let cr = Range {
                    start: rank * per,
                    count: per,
                };
                let rs = slice_tfq5_row_mixed(
                    &words,
                    &scales,
                    &rates,
                    &offs,
                    Some(&su),
                    Some(&sv),
                    r,
                    c,
                    cr,
                )
                .unwrap();
                let mut part = vec![0f64; rs.r as usize * rs.c as usize];
                dequantize_mixed(
                    &rs.words,
                    &rs.scales,
                    rs.r,
                    rs.c,
                    &rs.rowblk_rates,
                    &rs.rowblk_word_offs,
                    &pw.lut_fp16,
                    rs.su.as_deref(),
                    rs.sv.as_deref(),
                    &mut part,
                )
                .unwrap();
                for row in 0..r as usize {
                    let src = row * cr.count as usize;
                    let dst = row * c as usize + cr.start as usize;
                    recon_row[dst..dst + cr.count as usize]
                        .copy_from_slice(&part[src..src + cr.count as usize]);
                }
            }
            assert_eq!(full_w, recon_col);
            assert_eq!(full_w, recon_row);
        }
    }

    /// Port-added: the mixed Col-TP span takes its word offsets from the
    /// row-block table (not a uniform rate), counts scales per 128-block and
    /// refuses bad geometry/tables.
    #[test]
    fn mixed_col_span_geometry_and_refusals() {
        let rates = [3u8, 5, 7, 10];
        let c = 256u32;
        let table = pack_rowblk_meta(&rates, c).unwrap();
        let offs = offsets_from_table(&table, 4);
        assert_eq!(offs, vec![0, 1536, 4096, 7680, 12800]);
        let span = col_span_tfq5_mixed(
            512,
            c,
            &rates,
            &offs,
            Range {
                start: 128,
                count: 256,
            },
        )
        .unwrap();
        assert_eq!(
            span,
            Tfq5ColSpan {
                word_off: 1536,
                word_count: 6144,
                sc_off: 2,
                sc_count: 4,
                sv_off: 128,
                r: 256,
                c: 256,
            }
        );
        // Full rows select the whole table.
        let full = col_span_tfq5_mixed(
            512,
            c,
            &rates,
            &offs,
            Range {
                start: 0,
                count: 512,
            },
        )
        .unwrap();
        assert_eq!(
            (full.word_off, full.word_count, full.sc_off, full.sc_count),
            (0, 12800, 0, 8)
        );

        let range = Range {
            start: 0,
            count: 128,
        };
        assert_eq!(
            col_span_tfq5_mixed(512, c, &rates, &offs, Range { start: 64, count: 128 }),
            Err(Error::UnalignedTpShard)
        );
        assert_eq!(
            col_span_tfq5_mixed(512, c, &rates, &offs, Range { start: 0, count: 0 }),
            Err(Error::UnalignedTpShard)
        );
        assert_eq!(
            col_span_tfq5_mixed(300, c, &rates, &offs, Range { start: 0, count: 128 }),
            Err(Error::InvalidMatrixGeometry)
        );
        assert_eq!(
            col_span_tfq5_mixed(512, 200, &rates, &offs, range),
            Err(Error::InvalidMatrixGeometry)
        );
        assert_eq!(
            col_span_tfq5_mixed(512, 0, &rates, &offs, range),
            Err(Error::InvalidMatrixGeometry)
        );
        assert_eq!(
            col_span_tfq5_mixed(512, c, &rates[..3], &offs, range),
            Err(Error::InvalidMatrixGeometry)
        );
        assert_eq!(
            col_span_tfq5_mixed(512, c, &rates, &offs[..4], range),
            Err(Error::InvalidMatrixGeometry)
        );
        let mut backwards = offs.clone();
        backwards[3] = backwards[1] - 1;
        assert_eq!(
            col_span_tfq5_mixed(
                512,
                c,
                &rates,
                &backwards,
                Range { start: 128, count: 256 }
            ),
            Err(Error::InvalidMatrixGeometry)
        );
    }

    type MixedInputs = (Vec<u32>, Vec<u16>, Vec<u8>, Vec<u64>, Vec<u16>, Vec<u16>);

    fn mixed_inputs() -> MixedInputs {
        let rates = vec![3u8, 5];
        let table = pack_rowblk_meta(&rates, 256).unwrap();
        let offs = offsets_from_table(&table, 2);
        assert_eq!(offs, vec![0, 1536, 4096]);
        let words: Vec<u32> = (0..4096).map(|i| i as u32).collect();
        let scales: Vec<u16> = (0..4).map(|i| 1000 + i).collect();
        let su: Vec<u16> = (0..256).map(|i| 2000 + i).collect();
        let sv: Vec<u16> = (0..256).map(|i| 3000 + i).collect();
        (words, scales, rates, offs, su, sv)
    }

    /// Port-added: the mixed Col-TP slice rebases the row-block offsets,
    /// copies the exact word/scale spans and keeps su full while slicing sv.
    #[test]
    fn mixed_col_slice_exact_layout_and_refusals() {
        let (words, scales, rates, offs, su, sv) = mixed_inputs();
        let shard = slice_tfq5_col_mixed(
            &words,
            &scales,
            &rates,
            &offs,
            Some(&su),
            Some(&sv),
            256,
            256,
            Range {
                start: 128,
                count: 128,
            },
        )
        .unwrap();
        assert_eq!((shard.r, shard.c), (128, 256));
        assert_eq!(shard.rowblk_rates, vec![5]);
        assert_eq!(shard.rowblk_word_offs, vec![0, 2560]);
        assert_eq!(shard.words, words[1536..4096]);
        assert_eq!(shard.scales, scales[2..4]);
        assert_eq!(shard.su, Some(su[..].to_vec()));
        assert_eq!(shard.sv, Some(sv[128..256].to_vec()));

        let none = slice_tfq5_col_mixed(
            &words,
            &scales,
            &rates,
            &offs,
            None,
            None,
            256,
            256,
            Range {
                start: 0,
                count: 256,
            },
        )
        .unwrap();
        assert_eq!(none.r, 256);
        assert!(none.su.is_none() && none.sv.is_none());

        let row_range = Range {
            start: 128,
            count: 128,
        };
        assert_eq!(
            slice_tfq5_col_mixed(
                &words[..4095],
                &scales,
                &rates,
                &offs,
                Some(&su),
                Some(&sv),
                256,
                256,
                row_range
            )
            .map(|_| ()),
            Err(Error::InvalidMatrixGeometry)
        );
        assert_eq!(
            slice_tfq5_col_mixed(
                &words,
                &scales[..3],
                &rates,
                &offs,
                Some(&su),
                Some(&sv),
                256,
                256,
                row_range
            )
            .map(|_| ()),
            Err(Error::InvalidMatrixGeometry)
        );
        assert_eq!(
            slice_tfq5_col_mixed(
                &words,
                &scales,
                &rates,
                &offs,
                Some(&su[..255]),
                Some(&sv),
                256,
                256,
                row_range
            )
            .map(|_| ()),
            Err(Error::InvalidMatrixGeometry)
        );
        assert_eq!(
            slice_tfq5_col_mixed(
                &words,
                &scales,
                &rates,
                &offs,
                Some(&su),
                Some(&sv[..255]),
                256,
                256,
                row_range
            )
            .map(|_| ()),
            Err(Error::InvalidMatrixGeometry)
        );
        assert_eq!(
            slice_tfq5_col_mixed(
                &words,
                &scales,
                &rates,
                &offs,
                Some(&su),
                Some(&sv),
                256,
                256,
                Range { start: 64, count: 128 }
            )
            .map(|_| ()),
            Err(Error::UnalignedTpShard)
        );
        // An invalid rate is caught by the layout check and mapped to the
        // mixed shard's geometry refusal, before the span.
        let bad_rates = [3u8, 11];
        assert_eq!(
            slice_tfq5_col_mixed(
                &words,
                &scales,
                &bad_rates,
                &offs,
                Some(&su),
                Some(&sv),
                256,
                256,
                row_range
            )
            .map(|_| ()),
            Err(Error::InvalidMatrixGeometry)
        );
    }

    /// Port-added: the mixed Row-TP slice repacks per-rowblock offsets for
    /// the kept column blocks, slices su and keeps sv full.
    #[test]
    fn mixed_row_slice_exact_layout_and_refusals() {
        let (words, scales, rates, offs, su, sv) = mixed_inputs();
        let shard = slice_tfq5_row_mixed(
            &words,
            &scales,
            &rates,
            &offs,
            Some(&su),
            Some(&sv),
            256,
            256,
            Range {
                start: 128,
                count: 128,
            },
        )
        .unwrap();
        assert_eq!((shard.r, shard.c), (256, 128));
        assert_eq!(shard.rowblk_rates, vec![3, 5]);
        assert_eq!(shard.rowblk_word_offs, vec![0, 768, 2048]);
        let mut want_words = Vec::new();
        want_words.extend_from_slice(&words[768..1536]);
        want_words.extend_from_slice(&words[2816..4096]);
        assert_eq!(shard.words, want_words);
        assert_eq!(shard.scales, vec![scales[1], scales[3]]);
        assert_eq!(shard.su, Some(su[128..256].to_vec()));
        assert_eq!(shard.sv, Some(sv[..].to_vec()));

        let first = slice_tfq5_row_mixed(
            &words,
            &scales,
            &rates,
            &offs,
            None,
            None,
            256,
            256,
            Range {
                start: 0,
                count: 128,
            },
        )
        .unwrap();
        assert_eq!(first.rowblk_word_offs, vec![0, 768, 2048]);
        let mut want_first = Vec::new();
        want_first.extend_from_slice(&words[0..768]);
        want_first.extend_from_slice(&words[1536..2816]);
        assert_eq!(first.words, want_first);
        assert_eq!(first.scales, vec![scales[0], scales[2]]);
        assert!(first.su.is_none() && first.sv.is_none());

        let col_range = Range {
            start: 128,
            count: 128,
        };
        assert_eq!(
            slice_tfq5_row_mixed(
                &words,
                &scales[..3],
                &rates,
                &offs,
                Some(&su),
                Some(&sv),
                256,
                256,
                col_range
            )
            .map(|_| ()),
            Err(Error::InvalidMatrixGeometry)
        );
        assert_eq!(
            slice_tfq5_row_mixed(
                &words,
                &scales,
                &rates,
                &offs,
                Some(&su[..255]),
                Some(&sv),
                256,
                256,
                col_range
            )
            .map(|_| ()),
            Err(Error::InvalidMatrixGeometry)
        );
        assert_eq!(
            slice_tfq5_row_mixed(
                &words,
                &scales,
                &rates,
                &offs,
                Some(&su),
                Some(&sv[..255]),
                256,
                256,
                col_range
            )
            .map(|_| ()),
            Err(Error::InvalidMatrixGeometry)
        );
        assert_eq!(
            slice_tfq5_row_mixed(
                &words,
                &scales,
                &rates,
                &offs,
                Some(&su),
                Some(&sv),
                256,
                256,
                Range { start: 64, count: 128 }
            )
            .map(|_| ()),
            Err(Error::UnalignedTpShard)
        );
        let bad_rates = [3u8, 11];
        assert_eq!(
            slice_tfq5_row_mixed(
                &words,
                &scales,
                &bad_rates,
                &offs,
                Some(&su),
                Some(&sv),
                256,
                256,
                col_range
            )
            .map(|_| ()),
            Err(Error::InvalidMatrixGeometry)
        );
    }
}
