//! TFQ5 per-128-row-block mixed rate (`FLAG_PER_ROWBLK_RATE`) validation.
//!
//! Port of `zig/src/core/tfq5_mixed.zig` (485 lines), the validation half:
//! the row-block metadata table and the shard-level table accounting. The
//! dequantize and matvec references follow.

use crate::tfq_ranges::{self, Range};
use crate::tfq5_format::{self, Error, Tfp5Header, Tfp5TensorMeta};

/// The MoE activation mode (tfq5_mixed.zig:15 MoeActMode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeActMode {
    SwigluClamp,
    SwigluPlain,
    SwigluSoftcap,
}

impl MoeActMode {
    /// The kernel's integer for the mode (upstream's `@backingInt`).
    pub fn backing(self) -> u32 {
        match self {
            MoeActMode::SwigluClamp => 0,
            MoeActMode::SwigluPlain => 1,
            MoeActMode::SwigluSoftcap => 2,
        }
    }
}

/// A validated `FLAG_PER_ROWBLK_RATE` table (tfq5_mixed.zig:8 RowblkMeta).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowblkMeta {
    pub rates: Vec<u8>,
    pub word_offs: Vec<u64>,
}

/// `x` rounded up to eight bytes (tfq5_mixed.zig:46 alignUp8).
pub fn align_up8(x: u64) -> u64 {
    (x + 7) & !7
}

/// The exact byte size of one mixed-rate table for `nbr = r / 128` row blocks
/// (tfq5_mixed.zig:51 rowblkMetaBytes).
pub fn rowblk_meta_bytes(nbr: u32) -> u64 {
    align_up8(u64::from(nbr)) + (u64::from(nbr) + 1) * 8
}

/// Validate and view a mixed-rate table at `block_meta_off` (tfq5_mixed.zig
/// :56 validateRowblkMeta).
///
/// # Errors
/// A bad geometry, a table outside `bytes`, nonzero padding, an invalid rate,
/// or offsets that disagree with the running word count.
pub fn validate_rowblk_meta(
    bytes: &[u8],
    block_meta_off: u64,
    r: u32,
    c: u32,
    word_count: u64,
) -> Result<RowblkMeta, Error> {
    if r == 0 || c == 0 || r % 128 != 0 || c % 128 != 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    if block_meta_off < 64 || block_meta_off % 8 != 0 {
        return Err(Error::InvalidTfq5Shard);
    }
    let nbr = r / 128;
    let nbc = u64::from(c / 128);
    let total_bytes = rowblk_meta_bytes(nbr);
    let end = block_meta_off
        .checked_add(total_bytes)
        .ok_or(Error::Tfq5Overflow)?;
    if end > bytes.len() as u64 {
        return Err(Error::InvalidTfq5Shard);
    }
    let base = usize::try_from(block_meta_off).map_err(|_| Error::InvalidTfq5Shard)?;
    let rates = bytes[base..base + nbr as usize].to_vec();
    let pad_end = base + align_up8(u64::from(nbr)) as usize;
    if bytes[base + nbr as usize..pad_end].iter().any(|b| *b != 0) {
        return Err(Error::InvalidTfq5Shard);
    }
    let offs = &bytes[pad_end..][..(nbr as usize + 1) * 8];
    let word_offs: Vec<u64> = offs
        .chunks_exact(8)
        .map(|p| u64::from_le_bytes(p.try_into().expect("eight bytes")))
        .collect();
    if word_offs[0] != 0 {
        return Err(Error::InvalidTfq5Shard);
    }
    let mut cur: u64 = 0;
    for br in 0..nbr as usize {
        let rate = u32::from(rates[br]);
        if !tfq5_format::valid_rate_x2(rate) {
            return Err(Error::InvalidTfq5Rate);
        }
        let row_words = nbc
            .checked_mul(256 * u64::from(rate))
            .ok_or(Error::Tfq5Overflow)?;
        let next = cur.checked_add(row_words).ok_or(Error::Tfq5Overflow)?;
        if word_offs[br + 1] != next {
            return Err(Error::InvalidTfq5Shard);
        }
        cur = next;
    }
    if cur != word_count {
        return Err(Error::InvalidTfq5Shard);
    }
    Ok(RowblkMeta { rates, word_offs })
}

/// Build a canonical mixed-rate table for `rowblk_rates` and `c` columns
/// (tfq5_mixed.zig:88 packRowblkMeta).
///
/// # Errors
/// Empty rates, bad columns, an invalid rate or an unrepresentable count.
pub fn pack_rowblk_meta(rowblk_rates: &[u8], c: u32) -> Result<Vec<u8>, Error> {
    if rowblk_rates.is_empty() || c == 0 || c % 128 != 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    let nbr = u32::try_from(rowblk_rates.len()).map_err(|_| Error::Tfq5Overflow)?;
    let nbc = u64::from(c / 128);
    let total = usize::try_from(rowblk_meta_bytes(nbr)).map_err(|_| Error::Tfq5Overflow)?;
    let mut buf = vec![0u8; total];
    buf[..rowblk_rates.len()].copy_from_slice(rowblk_rates);
    let offs_off = align_up8(u64::from(nbr)) as usize;
    let mut cur: u64 = 0;
    for (br, rate) in rowblk_rates.iter().enumerate() {
        let rate = u32::from(*rate);
        if !tfq5_format::valid_rate_x2(rate) {
            return Err(Error::InvalidTfq5Rate);
        }
        cur = cur
            .checked_add(
                nbc.checked_mul(256 * u64::from(rate))
                    .ok_or(Error::Tfq5Overflow)?,
            )
            .ok_or(Error::Tfq5Overflow)?;
        buf[offs_off + (br + 1) * 8..][..8].copy_from_slice(&cur.to_le_bytes());
    }
    Ok(buf)
}

/// The byte end of the used su/sv vectors across a shard's metas
/// (tfq5_mixed.zig:457 susvUsedEnd).
///
/// # Errors
/// An offset plus a vector length past `u64`.
pub fn susv_used_end(off_su_sv: u64, metas: &[Tfp5TensorMeta]) -> Result<u64, Error> {
    let mut used_halfs: u64 = 0;
    for m in metas {
        if m.has_su() {
            used_halfs = used_halfs.max(
                u64::from(m.su_off)
                    .checked_add(u64::from(m.c))
                    .ok_or(Error::Tfq5Overflow)?,
            );
        }
        if m.has_sv() {
            used_halfs = used_halfs.max(
                u64::from(m.sv_off)
                    .checked_add(u64::from(m.r))
                    .ok_or(Error::Tfq5Overflow)?,
            );
        }
    }
    off_su_sv
        .checked_add(used_halfs.checked_mul(2).ok_or(Error::Tfq5Overflow)?)
        .ok_or(Error::Tfq5Overflow)
}

fn table_range(metas: &[Tfp5TensorMeta], i: usize) -> [Range; 1] {
    let m = &metas[i];
    [Range {
        section: 0,
        off: m.block_meta_off,
        len: if m.is_mixed() {
            rowblk_meta_bytes(m.r / 128)
        } else {
            0
        },
    }]
}

/// Refuse two mixed-rate tensors whose row-block tables share bytes, unless
/// one is an exact copy (tfq5_mixed.zig:472 checkBlockMetaTablesDisjoint).
///
/// # Errors
/// [`Error::Tfq5SharedTable`] on a partial overlap.
pub fn check_block_meta_tables_disjoint(metas: &[Tfp5TensorMeta]) -> Result<(), Error> {
    if tfq_ranges::first_shared(metas.len(), |i| table_range(metas, i)).is_some() {
        return Err(Error::Tfq5SharedTable);
    }
    Ok(())
}

/// Reject a `block_meta_off` overlapping the header, metadata, scales, used
/// su/sv, or weights (tfq5_mixed.zig:477 checkBlockMetaNonOverlap).
///
/// # Errors
/// [`Error::InvalidTfq5Shard`] on any overlap or an overflow.
pub fn check_block_meta_non_overlap(
    h: Tfp5Header,
    m: &Tfp5TensorMeta,
    meta_end: u64,
    sc_end: u64,
    susv_end: u64,
    w_end: u64,
) -> Result<(), Error> {
    let bm_end = m
        .block_meta_off
        .checked_add(rowblk_meta_bytes(m.r / 128))
        .ok_or(Error::Tfq5Overflow)?;
    let overlaps = m.block_meta_off < 64
        || (m.block_meta_off < meta_end && bm_end > h.off_meta)
        || (m.block_meta_off < sc_end && bm_end > h.off_scales)
        || (m.block_meta_off < susv_end && bm_end > h.off_su_sv)
        || (m.block_meta_off < w_end && bm_end > h.off_weights);
    if overlaps {
        return Err(Error::InvalidTfq5Shard);
    }
    Ok(())
}
