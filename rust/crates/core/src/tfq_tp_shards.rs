//! Materializing TFQ3/TFQ4/TFQ5 tensor-parallel shard builders.
//!
//! Port of the non-mixed half of `zig/src/core/tfq_tp.zig`: the even and
//! block TP ranges (`:49 computeEvenRange`, `:62 computeBlockRange`) and the
//! Col-TP/Row-TP shard builders (`sliceTfq5Col` `:150`, `sliceTfq5Row` `:222`,
//! `sliceTfq4Col` `:292`, `sliceTfq4Row` `:335`, `sliceTfq3Col` `:394`,
//! `sliceTfq3Row` `:430`). The mixed-rowblk half lives in `tfq_tp_mixed`.

use crate::tfq_tp::{self, Range, TpError};
use crate::{tfq4_format, tfq5_format};

/// Equal-width 128-aligned TP range (`tfq_tp.zig:49 computeEvenRange`).
///
/// # Errors
/// A zero world or rank outside it ([`TpError::InvalidTpConfig`]), a bad
/// total ([`TpError::InvalidMatrixGeometry`]), or a total not divisible by
/// the world or a sub-128 per-rank shard ([`TpError::UnalignedTpShard`]).
pub fn compute_even_range(total: u32, world: u32, rank: u32) -> Result<Range, TpError> {
    if world == 0 || rank >= world {
        return Err(TpError::InvalidTpConfig);
    }
    if total == 0 || total % tfq_tp::BLOCK_ALIGN != 0 {
        return Err(TpError::InvalidMatrixGeometry);
    }
    if total % world != 0 {
        return Err(TpError::UnalignedTpShard);
    }
    let per = total / world;
    if per % tfq_tp::BLOCK_ALIGN != 0 {
        return Err(TpError::UnalignedTpShard);
    }
    Ok(Range {
        start: rank * per,
        count: per,
    })
}

/// 128-block-aligned TP range with the remainder on the first ranks
/// (`tfq_tp.zig:62 computeBlockRange`).
///
/// # Errors
/// A zero world or rank outside it ([`TpError::InvalidTpConfig`]), a bad
/// total ([`TpError::InvalidMatrixGeometry`]), or fewer blocks than ranks
/// ([`TpError::UnalignedTpShard`]).
pub fn compute_block_range(total: u32, world: u32, rank: u32) -> Result<Range, TpError> {
    if world == 0 || rank >= world {
        return Err(TpError::InvalidTpConfig);
    }
    if total == 0 || total % tfq_tp::BLOCK_ALIGN != 0 {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let blocks = total / tfq_tp::BLOCK_ALIGN;
    if blocks < world {
        return Err(TpError::UnalignedTpShard);
    }
    let base = blocks / world;
    let rem = blocks % world;
    let b_count = base + u32::from(rank < rem);
    let b_start = rank * base + rank.min(rem);
    Ok(Range {
        start: b_start * tfq_tp::BLOCK_ALIGN,
        count: b_count * tfq_tp::BLOCK_ALIGN,
    })
}

fn fits(off: usize, count: usize, len: usize) -> bool {
    off.checked_add(count).is_some_and(|end| end <= len)
}

fn checked_len(a: usize, b: usize) -> Result<usize, TpError> {
    a.checked_mul(b).ok_or(TpError::InvalidMatrixGeometry)
}

/// An owned TFQ5 TP shard (`tfq_tp.zig:143 Tfq5Shard`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tfq5Shard {
    pub r: u32,
    pub c: u32,
    pub rate_x2: u32,
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
    pub su: Option<Vec<u16>>,
    pub sv: Option<Vec<u16>>,
}

/// Materializes a Col-TP slice (`[row_range, 0..c)`) of a TFQ5 matrix,
/// slicing `sv` and preserving `su` (`tfq_tp.zig:150 sliceTfq5Col`).
///
/// # Errors
/// [`TpError::InvalidMatrixGeometry`] for a short words/scales/su/sv plane;
/// a span or slice refusal from [`tfq_tp::col_span_tfq5`].
#[allow(clippy::too_many_arguments)]
pub fn slice_tfq5_col(
    words: &[u32],
    scales: &[u16],
    su: Option<&[u16]>,
    sv: Option<&[u16]>,
    r: u32,
    c: u32,
    rate_x2: u32,
    row_range: Range,
) -> Result<Tfq5Shard, TpError> {
    let span = tfq_tp::col_span_tfq5(r, c, rate_x2, row_range)?;
    if !fits(span.word_off, span.word_count, words.len())
        || !fits(span.sc_off, span.sc_count, scales.len())
    {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let out_w = words[span.word_off..span.word_off + span.word_count].to_vec();
    let out_sc = scales[span.sc_off..span.sc_off + span.sc_count].to_vec();

    let out_su = match su {
        Some(s) => {
            if s.len() < c as usize {
                return Err(TpError::InvalidMatrixGeometry);
            }
            Some(s[..c as usize].to_vec())
        }
        None => None,
    };
    let out_sv = match sv {
        Some(s) => {
            if s.len() < r as usize {
                return Err(TpError::InvalidMatrixGeometry);
            }
            let start = span.sv_off as usize;
            let count = span.r as usize;
            if !fits(start, count, s.len()) {
                return Err(TpError::InvalidMatrixGeometry);
            }
            Some(s[start..start + count].to_vec())
        }
        None => None,
    };
    Ok(Tfq5Shard {
        r: span.r,
        c: span.c,
        rate_x2,
        words: out_w,
        scales: out_sc,
        su: out_su,
        sv: out_sv,
    })
}

/// Materializes a Row-TP slice (`[0..r, col_range)`) of a TFQ5 matrix,
/// slicing `su` and preserving `sv` (`tfq_tp.zig:222 sliceTfq5Row`).
///
/// # Errors
/// [`TpError::InvalidMatrixGeometry`] for bad geometry or a short plane;
/// [`TpError::InvalidTfqBits`] for an invalid rate; a refusal from
/// [`tfq_tp::validate_aligned_slice`].
#[allow(clippy::too_many_arguments)]
pub fn slice_tfq5_row(
    words: &[u32],
    scales: &[u16],
    su: Option<&[u16]>,
    sv: Option<&[u16]>,
    r: u32,
    c: u32,
    rate_x2: u32,
    col_range: Range,
) -> Result<Tfq5Shard, TpError> {
    if r == 0 || r % tfq_tp::BLOCK_ALIGN != 0 {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let cr = tfq_tp::validate_aligned_slice(c, col_range.start, col_range.count)?;
    let rp = tfq5_format::rate_params(rate_x2).map_err(|_| TpError::InvalidTfqBits)?;
    let nbr = r as usize / 128;
    let nbc = c as usize / 128;
    let bc0 = cr.block_start() as usize;
    let nc_blk = cr.block_count() as usize;
    let bw = rp.block128_words as usize;
    let word_count = checked_len(nbr, checked_len(nbc, bw)?)?;
    let scale_count = checked_len(nbr, nbc)?;
    if words.len() < word_count || scales.len() < scale_count {
        return Err(TpError::InvalidMatrixGeometry);
    }

    let out_len = checked_len(nbr, checked_len(nc_blk, bw)?)?;
    let mut out_w = vec![0u32; out_len];
    let mut out_sc = vec![0u16; checked_len(nbr, nc_blk)?];
    for br in 0..nbr {
        let dst_sc = br * nc_blk;
        let src_sc = br * nbc + bc0;
        out_sc[dst_sc..dst_sc + nc_blk].copy_from_slice(&scales[src_sc..src_sc + nc_blk]);
        let dst_w = dst_sc * bw;
        let src_w = src_sc * bw;
        out_w[dst_w..dst_w + nc_blk * bw].copy_from_slice(&words[src_w..src_w + nc_blk * bw]);
    }

    let out_su = match su {
        Some(s) => {
            if s.len() < c as usize {
                return Err(TpError::InvalidMatrixGeometry);
            }
            let start = cr.start as usize;
            Some(s[start..start + cr.count as usize].to_vec())
        }
        None => None,
    };
    let out_sv = match sv {
        Some(s) => {
            if s.len() < r as usize {
                return Err(TpError::InvalidMatrixGeometry);
            }
            Some(s[..r as usize].to_vec())
        }
        None => None,
    };
    Ok(Tfq5Shard {
        r,
        c: cr.count,
        rate_x2,
        words: out_w,
        scales: out_sc,
        su: out_su,
        sv: out_sv,
    })
}

/// An owned TFQ4 TP shard (`tfq_tp.zig:283 Tfq4Shard`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tfq4Shard {
    pub r: u32,
    pub c: u32,
    pub b_bits: u32,
    pub r_sign_off: u32,
    pub k_sign_off: u32,
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
}

/// Materializes a Col-TP slice (`[row_range, 0..c)`) of a TFQ4 matrix
/// (`tfq_tp.zig:292 sliceTfq4Col`).
///
/// # Errors
/// [`TpError::InvalidTfqBits`] for a non-TFQ4 width,
/// [`TpError::InvalidMatrixGeometry`] for bad geometry or a short plane, or
/// a slice refusal from [`tfq_tp::validate_aligned_slice`].
#[allow(clippy::too_many_arguments)]
pub fn slice_tfq4_col(
    words: &[u32],
    scales: &[u16],
    r: u32,
    c: u32,
    b_bits: u32,
    row_range: Range,
) -> Result<Tfq4Shard, TpError> {
    if !tfq4_format::is_tfq4_bits(b_bits) {
        return Err(TpError::InvalidTfqBits);
    }
    if c == 0 || c % tfq_tp::BLOCK_ALIGN != 0 {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let rr = tfq_tp::validate_aligned_slice(r, row_range.start, row_range.count)?;
    let nbc = c as usize / 128;
    let blk_w: usize = if b_bits == 225 { 9 } else { 8 };
    let row_w = checked_len(nbc, blk_w)?;
    let want_words = checked_len(r as usize, row_w)?;
    let want_scales = (r as usize / 128)
        .checked_mul(nbc)
        .ok_or(TpError::InvalidMatrixGeometry)?;
    if words.len() < want_words || scales.len() < want_scales {
        return Err(TpError::InvalidMatrixGeometry);
    }

    let out_w_len = checked_len(rr.count as usize, row_w)?;
    let out_sc_len = checked_len(rr.block_count() as usize, nbc)?;
    let w_off = (rr.start as usize)
        .checked_mul(row_w)
        .ok_or(TpError::InvalidMatrixGeometry)?;
    if !fits(w_off, out_w_len, words.len()) {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let out_w = words[w_off..w_off + out_w_len].to_vec();
    let sc_off = (rr.block_start() as usize)
        .checked_mul(nbc)
        .ok_or(TpError::InvalidMatrixGeometry)?;
    if !fits(sc_off, out_sc_len, scales.len()) {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let out_sc = scales[sc_off..sc_off + out_sc_len].to_vec();
    Ok(Tfq4Shard {
        r: rr.count,
        c,
        b_bits,
        r_sign_off: rr.start,
        k_sign_off: 0,
        words: out_w,
        scales: out_sc,
    })
}

/// Materializes a Row-TP slice (`[0..r, col_range)`) of a TFQ4 matrix
/// (`tfq_tp.zig:335 sliceTfq4Row`).
///
/// # Errors
/// [`TpError::InvalidTfqBits`] for a non-TFQ4 width,
/// [`TpError::InvalidMatrixGeometry`] for bad geometry or a short plane, or
/// a slice refusal from [`tfq_tp::validate_aligned_slice`].
#[allow(clippy::too_many_arguments)]
pub fn slice_tfq4_row(
    words: &[u32],
    scales: &[u16],
    r: u32,
    c: u32,
    b_bits: u32,
    col_range: Range,
) -> Result<Tfq4Shard, TpError> {
    if !tfq4_format::is_tfq4_bits(b_bits) {
        return Err(TpError::InvalidTfqBits);
    }
    if r == 0 || r % tfq_tp::BLOCK_ALIGN != 0 {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let cr = tfq_tp::validate_aligned_slice(c, col_range.start, col_range.count)?;
    let nbr = r as usize / 128;
    let nbc = c as usize / 128;
    let bc0 = cr.block_start() as usize;
    let nc_blk = cr.block_count() as usize;
    let blk_w: usize = if b_bits == 225 { 9 } else { 8 };
    let want_words = checked_len(r as usize, checked_len(nbc, blk_w)?)?;
    let want_scales = checked_len(nbr, nbc)?;
    if words.len() < want_words || scales.len() < want_scales {
        return Err(TpError::InvalidMatrixGeometry);
    }

    let row_w = checked_len(nc_blk, blk_w)?;
    let mut out_w = vec![0u32; checked_len(r as usize, row_w)?];
    let mut out_sc = vec![0u16; checked_len(nbr, nc_blk)?];
    for row in 0..r as usize {
        let dst = row * row_w;
        let src = (row * nbc + bc0) * blk_w;
        out_w[dst..dst + row_w].copy_from_slice(&words[src..src + row_w]);
    }
    for br in 0..nbr {
        let dst = br * nc_blk;
        let src = br * nbc + bc0;
        out_sc[dst..dst + nc_blk].copy_from_slice(&scales[src..src + nc_blk]);
    }
    Ok(Tfq4Shard {
        r,
        c: cr.count,
        b_bits,
        r_sign_off: 0,
        k_sign_off: cr.start,
        words: out_w,
        scales: out_sc,
    })
}

/// An owned TFQ3 TP shard (`tfq_tp.zig:382 Tfq3Shard`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tfq3Shard {
    pub r: u32,
    pub c: u32,
    pub b_bits: u32,
    pub r_sign_off: u32,
    pub k_sign_off: u32,
    pub bc_lead: u32,
    pub words: Vec<u32>,
    pub scales: Vec<u16>,
}

fn tfq3_block_width(b_bits: u32) -> Result<usize, TpError> {
    if !(3..=5).contains(&b_bits) {
        return Err(TpError::InvalidTfqBits);
    }
    Ok(b_bits as usize * 2 * 32)
}

/// Materializes a Col-TP slice (`[row_range, 0..c)`) of a TFQ3 matrix
/// (`tfq_tp.zig:394 sliceTfq3Col`).
///
/// # Errors
/// [`TpError::InvalidTfqBits`] for a width outside 3..=5,
/// [`TpError::InvalidMatrixGeometry`] for bad geometry or a short plane, or
/// a slice refusal from [`tfq_tp::validate_aligned_slice`].
#[allow(clippy::too_many_arguments)]
pub fn slice_tfq3_col(
    words: &[u32],
    scales: &[u16],
    r: u32,
    c: u32,
    b_bits: u32,
    row_range: Range,
) -> Result<Tfq3Shard, TpError> {
    let blk_w = tfq3_block_width(b_bits)?;
    if c == 0 || c % tfq_tp::BLOCK_ALIGN != 0 {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let rr = tfq_tp::validate_aligned_slice(r, row_range.start, row_range.count)?;
    let nbc = c as usize / 128;
    let rb_w = checked_len(nbc, blk_w)?;
    let nrb = r as usize / 16;
    let want_words = checked_len(nrb, rb_w)?;
    let want_scales = checked_len(r as usize / 128, nbc)?;
    if words.len() < want_words || scales.len() < want_scales {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let rb0 = rr.start as usize / 16;
    let nr_rb = rr.count as usize / 16;
    let out_w_len = checked_len(nr_rb, rb_w)?;
    let out_sc_len = checked_len(rr.block_count() as usize, nbc)?;
    let w_off = checked_len(rb0, rb_w)?;
    if !fits(w_off, out_w_len, words.len()) {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let out_w = words[w_off..w_off + out_w_len].to_vec();
    let sc_off = rr.block_start() as usize * nbc;
    if !fits(sc_off, out_sc_len, scales.len()) {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let out_sc = scales[sc_off..sc_off + out_sc_len].to_vec();
    Ok(Tfq3Shard {
        r: rr.count,
        c,
        b_bits,
        r_sign_off: rr.start,
        k_sign_off: 0,
        bc_lead: 0,
        words: out_w,
        scales: out_sc,
    })
}

/// Materializes a Row-TP slice (`[0..r, col_range)`) of a TFQ3 matrix,
/// keeping one predecessor column block when `bc0 > 0`
/// (`tfq_tp.zig:430 sliceTfq3Row`).
///
/// # Errors
/// [`TpError::InvalidTfqBits`] for a width outside 3..=5,
/// [`TpError::InvalidMatrixGeometry`] for bad geometry or a short plane, or
/// a slice refusal from [`tfq_tp::validate_aligned_slice`].
#[allow(clippy::too_many_arguments)]
pub fn slice_tfq3_row(
    words: &[u32],
    scales: &[u16],
    r: u32,
    c: u32,
    b_bits: u32,
    col_range: Range,
) -> Result<Tfq3Shard, TpError> {
    let blk_w = tfq3_block_width(b_bits)?;
    if r == 0 || r % tfq_tp::BLOCK_ALIGN != 0 {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let cr = tfq_tp::validate_aligned_slice(c, col_range.start, col_range.count)?;
    let nbr = r as usize / 128;
    let nbc = c as usize / 128;
    let nrb = r as usize / 16;
    let bc0 = cr.block_start() as usize;
    let nc_blk = cr.block_count() as usize;
    let bc_lead: usize = usize::from(bc0 > 0);
    let stored_bc = nc_blk + bc_lead;
    let want_words = checked_len(nrb, checked_len(nbc, blk_w)?)?;
    let want_scales = checked_len(nbr, nbc)?;
    if words.len() < want_words || scales.len() < want_scales {
        return Err(TpError::InvalidMatrixGeometry);
    }

    let row_w = checked_len(stored_bc, blk_w)?;
    let mut out_w = vec![0u32; checked_len(nrb, row_w)?];
    let mut out_sc = vec![0u16; checked_len(nbr, nc_blk)?];
    for rb in 0..nrb {
        let dst = rb * row_w;
        let src = (rb * nbc + (bc0 - bc_lead)) * blk_w;
        out_w[dst..dst + row_w].copy_from_slice(&words[src..src + row_w]);
    }
    for br in 0..nbr {
        let dst = br * nc_blk;
        let src = br * nbc + bc0;
        out_sc[dst..dst + nc_blk].copy_from_slice(&scales[src..src + nc_blk]);
    }
    Ok(Tfq3Shard {
        r,
        c: cr.count,
        b_bits,
        r_sign_off: 0,
        k_sign_off: cr.start,
        bc_lead: bc_lead as u32,
        words: out_w,
        scales: out_sc,
    })
}
