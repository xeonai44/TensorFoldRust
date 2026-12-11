//! TFQ5 per-128-row-block mixed rate (`FLAG_PER_ROWBLK_RATE`) validation.
//!
//! Port of `zig/src/core/tfq5_mixed.zig` (485 lines), the validation half:
//! the row-block metadata table and the shard-level table accounting. The
//! dequantize and matvec references follow.

use crate::tfq_ranges::{self, Range};
use crate::tfq5_format::{self, Error, Tfp5Header, Tfp5Shard, Tfp5TensorMeta};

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

/// The three expert projections (tfq5_mixed.zig:13 MoeProj).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeProj {
    Gate,
    Up,
    Down,
}

impl MoeProj {
    /// The kernel's integer for the projection (upstream's `@backingInt`).
    pub fn backing(self) -> u32 {
        match self {
            MoeProj::Gate => 0,
            MoeProj::Up => 1,
            MoeProj::Down => 2,
        }
    }
}

/// One expert projection's offsets inside a MoE shard
/// (tfq5_mixed.zig:21 ExpertMeta).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertMeta {
    pub gate_word_off: u64,
    pub up_word_off: u64,
    pub down_word_off: u64,
    pub gate_sc_off: u32,
    pub up_sc_off: u32,
    pub down_sc_off: u32,
    pub gate_su_off: u32,
    pub gate_sv_off: u32,
    pub up_su_off: u32,
    pub up_sv_off: u32,
    pub down_su_off: u32,
    pub down_sv_off: u32,
    pub gate_rate_x2: u32,
    pub up_rate_x2: u32,
    pub down_rate_x2: u32,
    pub flags: u32,
    pub pad0: u32,
}

impl ExpertMeta {
    /// The record's 80 wire bytes, every word native-endian in the struct's
    /// order (the kernel's ABI; the port's safe shape of upstream's
    /// `sliceAsBytes`).
    pub fn as_bytes(&self) -> [u8; 80] {
        let mut out = [0u8; 80];
        let mut at = 0;
        for v in [self.gate_word_off, self.up_word_off, self.down_word_off] {
            out[at..at + 8].copy_from_slice(&v.to_ne_bytes());
            at += 8;
        }
        for v in [
            self.gate_sc_off,
            self.up_sc_off,
            self.down_sc_off,
            self.gate_su_off,
            self.gate_sv_off,
            self.up_su_off,
            self.up_sv_off,
            self.down_su_off,
            self.down_sv_off,
            self.gate_rate_x2,
            self.up_rate_x2,
            self.down_rate_x2,
            self.flags,
            self.pad0,
        ] {
            out[at..at + 4].copy_from_slice(&v.to_ne_bytes());
            at += 4;
        }
        out
    }
}

/// A parsed MoE tensor name (tfq5_mixed.zig:253 ParsedExpertTensor).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedExpertTensor {
    pub expert: u32,
    pub proj: MoeProj,
}

/// Parse `e{E}.gate|up|down`, `experts.{E}.{gate|up|down}_proj` or
/// `w1|w3|w2` (tfq5_mixed.zig:256 parseMoeTensorName).
pub fn parse_moe_tensor_name(raw: &[u8]) -> Option<ParsedExpertTensor> {
    let mut name = raw;
    if let Some(stripped) = name.strip_suffix(b".weight") {
        name = stripped;
    }
    let dot = name.iter().rposition(|b| *b == b'.')?;
    let leaf = &name[dot + 1..];
    let proj = match leaf {
        b"gate" | b"gate_proj" | b"w1" => MoeProj::Gate,
        b"up" | b"up_proj" | b"w3" => MoeProj::Up,
        b"down" | b"down_proj" | b"w2" => MoeProj::Down,
        _ => return None,
    };
    let head = &name[..dot];
    let prev_dot = head.iter().rposition(|b| *b == b'.');
    let seg = if let Some(p) = prev_dot {
        &head[p + 1..]
    } else {
        head
    };
    let digits = if seg.len() > 1 && (seg[0] == b'e' || seg[0] == b'E') {
        &seg[1..]
    } else {
        seg
    };
    if digits.is_empty() {
        return None;
    }
    let text = std::str::from_utf8(digits).ok()?;
    let expert: u32 = text.parse().ok()?;
    Some(ParsedExpertTensor { expert, proj })
}

/// Validate a `moe_L{ll}.tffp5` shard and pack per-expert `(gate, up, down)`
/// metadata for `[first, first + count)` (tfq5_mixed.zig:280 buildMoeMetas).
///
/// # Errors
/// Bad geometry, a mixed-rate tensor, an unparsable or duplicate name, a
/// shape disagreement, or an expert missing a projection.
pub fn build_moe_metas(
    shard: &Tfp5Shard<'_>,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    first: u32,
    count: u32,
) -> Result<Vec<ExpertMeta>, Error> {
    if num_experts == 0 || count == 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    let stop = first.checked_add(count).ok_or(Error::InvalidTfq5Geometry)?;
    if stop > num_experts {
        return Err(Error::InvalidTfq5Geometry);
    }
    if hidden == 0 || inter == 0 || hidden % 128 != 0 || inter % 128 != 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    if shard.metas().len() != num_experts as usize * 3 {
        return Err(Error::InvalidTfq5Shard);
    }
    let mut out = vec![ExpertMeta::default(); count as usize];
    let mut seen = vec![0u8; num_experts as usize];
    for m in shard.metas() {
        if m.is_mixed() {
            return Err(Error::InvalidTfq5Rate);
        }
        let parsed = parse_moe_tensor_name(m.name_slice()).ok_or(Error::InvalidTfq5Shard)?;
        if parsed.expert >= num_experts {
            return Err(Error::InvalidTfq5Shard);
        }
        let bit: u8 = 1 << parsed.proj.backing();
        if seen[parsed.expert as usize] & bit != 0 {
            return Err(Error::InvalidTfq5Shard);
        }
        seen[parsed.expert as usize] |= bit;

        let want_r = if parsed.proj == MoeProj::Down {
            hidden
        } else {
            inter
        };
        let want_c = if parsed.proj == MoeProj::Down {
            inter
        } else {
            hidden
        };
        if m.r != want_r || m.c != want_c {
            return Err(Error::InvalidTfq5Geometry);
        }
        if parsed.expert < first || parsed.expert >= stop {
            continue;
        }
        let dst = &mut out[(parsed.expert - first) as usize];
        match parsed.proj {
            MoeProj::Gate => {
                dst.gate_word_off = m.word_off;
                dst.gate_sc_off = m.sc_off;
                dst.gate_su_off = m.su_off;
                dst.gate_sv_off = m.sv_off;
                dst.gate_rate_x2 = m.rate_x2;
                if m.has_su() {
                    dst.flags |= 1 << 0;
                }
                if m.has_sv() {
                    dst.flags |= 1 << 1;
                }
            }
            MoeProj::Up => {
                dst.up_word_off = m.word_off;
                dst.up_sc_off = m.sc_off;
                dst.up_su_off = m.su_off;
                dst.up_sv_off = m.sv_off;
                dst.up_rate_x2 = m.rate_x2;
                if m.has_su() {
                    dst.flags |= 1 << 2;
                }
                if m.has_sv() {
                    dst.flags |= 1 << 3;
                }
            }
            MoeProj::Down => {
                dst.down_word_off = m.word_off;
                dst.down_sc_off = m.sc_off;
                dst.down_su_off = m.su_off;
                dst.down_sv_off = m.sv_off;
                dst.down_rate_x2 = m.rate_x2;
                if m.has_su() {
                    dst.flags |= 1 << 4;
                }
                if m.has_sv() {
                    dst.flags |= 1 << 5;
                }
            }
        }
    }
    if seen.iter().any(|mask| *mask != 0b111) {
        return Err(Error::InvalidTfq5Shard);
    }
    Ok(out)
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

/// The rates and offsets must describe `words_len` words
/// (tfq5_mixed.zig:111 checkMixedLayout).
///
/// # Errors
/// Bad geometry, a short table or word span, an invalid rate, or offsets
/// that disagree with the running count.
pub fn check_mixed_layout(
    r: u32,
    c: u32,
    rowblk_rates: &[u8],
    rowblk_word_offs: &[u64],
    words_len: usize,
) -> Result<(), Error> {
    if r == 0 || c == 0 || r % 128 != 0 || c % 128 != 0 {
        return Err(Error::InvalidTfq5Geometry);
    }
    let nbr = r as usize / 128;
    let nbc = u64::from(c / 128);
    if rowblk_rates.len() < nbr || rowblk_word_offs.len() < nbr + 1 {
        return Err(Error::InvalidTfq5Geometry);
    }
    if rowblk_word_offs[0] != 0 {
        return Err(Error::InvalidTfq5Shard);
    }
    let mut cur: u64 = 0;
    for br in 0..nbr {
        let rate = u32::from(rowblk_rates[br]);
        if !tfq5_format::valid_rate_x2(rate) {
            return Err(Error::InvalidTfq5Rate);
        }
        let row_words = nbc
            .checked_mul(256 * u64::from(rate))
            .ok_or(Error::Tfq5Overflow)?;
        cur = cur.checked_add(row_words).ok_or(Error::Tfq5Overflow)?;
        if rowblk_word_offs[br + 1] != cur {
            return Err(Error::InvalidTfq5Shard);
        }
    }
    if (words_len as u64) < cur {
        return Err(Error::InvalidTfq5Geometry);
    }
    Ok(())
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

/// Reference f64 dequantization of a mixed-rate `[r, c]` matrix with
/// optional su/sv (tfq5_mixed.zig:135 dequantizeMixed).
///
/// # Errors
/// A bad mixed layout, short scales/output, or a short su/sv.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_mixed(
    words: &[u32],
    scales_u16: &[u16],
    r: u32,
    c: u32,
    rowblk_rates: &[u8],
    rowblk_word_offs: &[u64],
    lut_fp16: &[u16],
    su_u16: Option<&[u16]>,
    sv_u16: Option<&[u16]>,
    out_w: &mut [f64],
) -> Result<(), Error> {
    check_mixed_layout(r, c, rowblk_rates, rowblk_word_offs, words.len())?;
    let es = tfq5_format::mat_scales(r, c);
    if scales_u16.len() < es as usize || out_w.len() < r as usize * c as usize {
        return Err(Error::InvalidTfq5Geometry);
    }
    if let Some(su) = su_u16 {
        if su.len() < c as usize {
            return Err(Error::InvalidTfq5Geometry);
        }
    }
    if let Some(sv) = sv_u16 {
        if sv.len() < r as usize {
            return Err(Error::InvalidTfq5Geometry);
        }
    }
    let nbr = r as usize / 128;
    let nbc = c as usize / 128;
    let mut blk = [0.0f64; 128 * 128];
    for br in 0..nbr {
        let rate_x2 = u32::from(rowblk_rates[br]);
        let rp = tfq5_format::rate_params(rate_x2)?;
        let row_base = rowblk_word_offs[br] as usize;
        for bc in 0..nbc {
            let idx = br * nbc + bc;
            let b_off = row_base + bc * rp.block128_words as usize;
            tfq5_format::dequantize_block128(
                &words[b_off..][..rp.block128_words as usize],
                scales_u16[idx],
                rate_x2,
                lut_fp16,
                &mut blk,
            )?;
            for lr in 0..128 {
                let row_off = (br * 128 + lr) * c as usize + bc * 128;
                out_w[row_off..][..128].copy_from_slice(&blk[lr * 128..][..128]);
            }
        }
    }
    if let Some(sv) = sv_u16 {
        for (row, s) in sv.iter().take(r as usize).enumerate() {
            let sv_f = crate::exl3_format::f64_of_f16_bits(*s);
            let row_off = row * c as usize;
            for v in &mut out_w[row_off..][..c as usize] {
                *v *= sv_f;
            }
        }
    }
    if let Some(su) = su_u16 {
        for row in 0..r as usize {
            let row_off = row * c as usize;
            for (col, s) in su.iter().take(c as usize).enumerate() {
                let su_f = crate::exl3_format::f64_of_f16_bits(*s);
                out_w[row_off + col] *= su_f;
            }
        }
    }
    Ok(())
}

/// Reference f64 matvec for a mixed-rate matrix using the factored FWHT-128
/// (tfq5_mixed.zig:189 matvecRefMixed).
///
/// # Errors
/// A bad mixed layout, short scales/input/output, or a short su/sv.
#[allow(clippy::too_many_arguments)]
pub fn matvec_ref_mixed(
    words: &[u32],
    scales_u16: &[u16],
    r: u32,
    c: u32,
    rowblk_rates: &[u8],
    rowblk_word_offs: &[u64],
    lut_fp16: &[u16],
    su_u16: Option<&[u16]>,
    sv_u16: Option<&[u16]>,
    x: &[f32],
    y_out: &mut [f64],
) -> Result<(), Error> {
    check_mixed_layout(r, c, rowblk_rates, rowblk_word_offs, words.len())?;
    let es = tfq5_format::mat_scales(r, c);
    if scales_u16.len() < es as usize || x.len() < c as usize || y_out.len() < r as usize {
        return Err(Error::InvalidTfq5Geometry);
    }
    if let Some(su) = su_u16 {
        if su.len() < c as usize {
            return Err(Error::InvalidTfq5Geometry);
        }
    }
    if let Some(sv) = sv_u16 {
        if sv.len() < r as usize {
            return Err(Error::InvalidTfq5Geometry);
        }
    }
    let nbr = r as usize / 128;
    let nbc = c as usize / 128;
    let mut tile_bits = [0u16; 256];
    let mut x_rot = [0.0f64; 128];
    let mut acc = [0.0f64; 128];
    for br in 0..nbr {
        let rate_x2 = u32::from(rowblk_rates[br]);
        let rp = tfq5_format::rate_params(rate_x2)?;
        let row_base = rowblk_word_offs[br] as usize;
        acc.fill(0.0);
        for bc in 0..nbc {
            for (lc, xr) in x_rot.iter_mut().enumerate() {
                let col = bc * 128 + lc;
                let su_f = su_u16.map_or(1.0, |su| crate::exl3_format::f64_of_f16_bits(su[col]));
                *xr = f64::from(x[col]) * su_f;
            }
            tfq5_format::fwht128(&mut x_rot);
            let idx = br * nbc + bc;
            let scale = crate::exl3_format::f64_of_f16_bits(scales_u16[idx]);
            let b_off = row_base + bc * rp.block128_words as usize;
            for tc8 in 0..8 {
                for tr8 in 0..8 {
                    let t_off = b_off + (8 * tc8 + tr8) * rp.tile_words as usize;
                    tfq5_format::decode_tile_fp16_bits(
                        &words[t_off..][..rp.tile_words as usize],
                        rate_x2,
                        lut_fp16,
                        &mut tile_bits,
                    )?;
                    for lr in 0..16 {
                        let mut sum = 0.0f64;
                        for lc in 0..16 {
                            let w = crate::exl3_format::f64_of_f16_bits(tile_bits[lr * 16 + lc]);
                            sum += w * x_rot[tc8 * 16 + lc];
                        }
                        acc[tr8 * 16 + lr] += sum * scale;
                    }
                }
            }
        }
        tfq5_format::fwht128(&mut acc);
        for (lr, a) in acc.iter().enumerate() {
            let row = br * 128 + lr;
            let sv_f = sv_u16.map_or(1.0, |sv| crate::exl3_format::f64_of_f16_bits(sv[row]));
            y_out[row] = a * sv_f;
        }
    }
    Ok(())
}

/// `x` rounded once to bf16 and back (tfq5_mixed.zig:348 roundBf16F64).
fn round_bf16_f64(x: f64) -> f64 {
    let f = x as f32;
    let bits = f.to_bits();
    let r = bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1);
    f64::from(f32::from_bits(r & 0xFFFF_0000))
}

/// The reference SwiGLU activation matching the TFQ5 MoE kernels: clamp,
/// plain, or tanh softcap (tfq5_mixed.zig:356 moeActivateF64).
pub fn moe_activate_f64(g: f64, u: f64, mode: MoeActMode, param0: f32, param1: f32) -> f64 {
    match mode {
        MoeActMode::SwigluSoftcap => {
            let gc = f64::from(param0);
            let uc = f64::from(param1);
            let raw = round_bf16_f64(g);
            let g_cap = gc * (raw / gc).tanh();
            let u_cap = uc * (round_bf16_f64(u) / uc).tanh();
            let sig = 1.0 / (1.0 + (-raw).exp());
            (g_cap * sig) * u_cap
        }
        MoeActMode::SwigluClamp => {
            let mut gv = g;
            let mut uv = u;
            if param0 > 0.0 {
                let lim = f64::from(param0);
                gv = gv.min(lim);
                uv = uv.max(-lim).min(lim);
            }
            (gv / (1.0 + (-gv).exp())) * uv
        }
        MoeActMode::SwigluPlain => (g / (1.0 + (-g).exp())) * u,
    }
}

/// The CPU f64 reference for one TFQ5 MoE expert
/// (`down(act(gate(x), up(x)))`) with mixed per-projection rates
/// (tfq5_mixed.zig:382 moeExpertRef).
///
/// # Errors
/// A rate or geometry refusal, or a section shorter than its record.
#[allow(clippy::too_many_arguments)]
pub fn moe_expert_ref(
    words: &[u32],
    scales: &[u16],
    su_sv: &[u16],
    em: &ExpertMeta,
    hidden: u32,
    inter: u32,
    lut_fp16: &[u16],
    x: &[f32],
    mode: MoeActMode,
    param0: f32,
    param1: f32,
    y_out: &mut [f64],
) -> Result<(), Error> {
    let mut g_y = vec![0f64; inter as usize];
    let mut u_y = vec![0f64; inter as usize];
    let mut act = vec![0f32; inter as usize];

    let g_su = if em.flags & 1 != 0 {
        Some(&su_sv[em.gate_su_off as usize..][..hidden as usize])
    } else {
        None
    };
    let g_sv = if em.flags & 2 != 0 {
        Some(&su_sv[em.gate_sv_off as usize..][..inter as usize])
    } else {
        None
    };
    let u_su = if em.flags & 4 != 0 {
        Some(&su_sv[em.up_su_off as usize..][..hidden as usize])
    } else {
        None
    };
    let u_sv = if em.flags & 8 != 0 {
        Some(&su_sv[em.up_sv_off as usize..][..inter as usize])
    } else {
        None
    };
    let d_su = if em.flags & 16 != 0 {
        Some(&su_sv[em.down_su_off as usize..][..inter as usize])
    } else {
        None
    };
    let d_sv = if em.flags & 32 != 0 {
        Some(&su_sv[em.down_sv_off as usize..][..hidden as usize])
    } else {
        None
    };

    let g_wc = tfq5_format::tensor_u32_words(inter, hidden, em.gate_rate_x2)? as usize;
    let u_wc = tfq5_format::tensor_u32_words(inter, hidden, em.up_rate_x2)? as usize;
    let d_wc = tfq5_format::tensor_u32_words(hidden, inter, em.down_rate_x2)? as usize;
    let sc_gu = tfq5_format::mat_scales(inter, hidden) as usize;
    let sc_dn = tfq5_format::mat_scales(hidden, inter) as usize;

    tfq5_format::matvec_ref(
        &words[em.gate_word_off as usize..][..g_wc],
        &scales[em.gate_sc_off as usize..][..sc_gu],
        inter,
        hidden,
        em.gate_rate_x2,
        lut_fp16,
        g_su,
        g_sv,
        x,
        &mut g_y,
    )?;
    tfq5_format::matvec_ref(
        &words[em.up_word_off as usize..][..u_wc],
        &scales[em.up_sc_off as usize..][..sc_gu],
        inter,
        hidden,
        em.up_rate_x2,
        lut_fp16,
        u_su,
        u_sv,
        x,
        &mut u_y,
    )?;
    for (i, a) in act.iter_mut().enumerate() {
        *a = moe_activate_f64(g_y[i], u_y[i], mode, param0, param1) as f32;
    }
    tfq5_format::matvec_ref(
        &words[em.down_word_off as usize..][..d_wc],
        &scales[em.down_sc_off as usize..][..sc_dn],
        hidden,
        inter,
        em.down_rate_x2,
        lut_fp16,
        d_su,
        d_sv,
        &act,
        y_out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compact, HuggingFace and w-names parse; an attention tensor does not
    /// (tfq5_format_test.zig:352).
    #[test]
    fn tensor_names_parse_in_every_spelling() {
        let g = parse_moe_tensor_name(b"e7.gate").unwrap();
        assert_eq!((g.expert, g.proj), (7, MoeProj::Gate));
        let u = parse_moe_tensor_name(b"layers.4.mlp.experts.12.up_proj.weight").unwrap();
        assert_eq!((u.expert, u.proj), (12, MoeProj::Up));
        let d = parse_moe_tensor_name(b"experts.0.w2").unwrap();
        assert_eq!((d.expert, d.proj), (0, MoeProj::Down));
        assert_eq!(parse_moe_tensor_name(b"layers.0.self_attn.q_proj"), None);
        assert_eq!(parse_moe_tensor_name(b"e.gate"), None);
        assert_eq!(parse_moe_tensor_name(b"e1.gate_proj.weight.w"), None);
    }

    /// The three projections pack into one expert record with every su/sv
    /// flag, and the geometry gates refuse by name (tfq5's MoE metadata
    /// walk, the builder half).
    #[test]
    fn the_moe_metas_pack_the_three_projections() {
        let bytes = crate::tfq5_fixtures::moe_shard();
        let shard = crate::tfq5_format::validate_tfp5_shard(&bytes).unwrap();
        let metas = build_moe_metas(&shard, 1, 128, 128, 0, 1).unwrap();
        assert_eq!(metas.len(), 1);
        let m = metas[0];
        assert_eq!(m.flags, 0b11_1111);
        assert_eq!(
            (m.gate_word_off, m.up_word_off, m.down_word_off),
            (0, 1536, 3072)
        );
        assert_eq!((m.gate_sc_off, m.up_sc_off, m.down_sc_off), (0, 1, 2));
        assert_eq!((m.gate_rate_x2, m.up_rate_x2, m.down_rate_x2), (6, 6, 6));
        assert_eq!(std::mem::size_of::<ExpertMeta>(), 80);
        // the byte serializer follows the struct's own field offsets
        assert_eq!(std::mem::offset_of!(ExpertMeta, gate_sc_off), 24);
        assert_eq!(std::mem::offset_of!(ExpertMeta, down_word_off), 16);
        assert_eq!(std::mem::offset_of!(ExpertMeta, pad0), 76);
        let raw = m.as_bytes();
        assert_eq!(&raw[24..28], &m.gate_sc_off.to_ne_bytes());
        assert_eq!(&raw[16..24], &m.down_word_off.to_ne_bytes());
        assert_eq!(&raw[76..80], &m.pad0.to_ne_bytes());

        // the shard holds one expert's records, not two's
        assert_eq!(
            build_moe_metas(&shard, 2, 128, 128, 0, 1),
            Err(Error::InvalidTfq5Shard)
        );
        // a slice past the expert count and a bad width refuse
        assert_eq!(
            build_moe_metas(&shard, 1, 128, 128, 1, 1),
            Err(Error::InvalidTfq5Geometry)
        );
        assert_eq!(
            build_moe_metas(&shard, 1, 64, 128, 0, 1),
            Err(Error::InvalidTfq5Geometry)
        );
        // a duplicated projection is refused by the seen mask
        let mut dup = crate::tfq5_fixtures::moe_shard();
        dup[64 + 128 + 3..64 + 128 + 5].copy_from_slice(b"ga");
        let shard = crate::tfq5_format::validate_tfp5_shard(&dup).unwrap();
        assert_eq!(
            build_moe_metas(&shard, 1, 128, 128, 0, 1),
            Err(Error::InvalidTfq5Shard)
        );
    }

    /// The mixed-rate factored matvec equals the dense dequantization dotted
    /// with the input (tfq5_format_test.zig:234's parity assertion, the
    /// reference half).
    #[test]
    fn the_mixed_matvec_matches_the_dense_dequantize() {
        use crate::exl3_format::f64_of_f16_rounded;
        use crate::tfq5_format::{
            build_canonical_pwv5, pack_tile_symbols, rate_params, validate_pwv5_tables,
        };
        let info = validate_pwv5_tables(&build_canonical_pwv5()).unwrap();
        let rates = [3u8, 6, 10];
        let (r, c) = (384u32, 128u32);
        let table = pack_rowblk_meta(&rates, c).unwrap();
        let offs: Vec<u64> = table[table.len() - 4 * 8..]
            .chunks_exact(8)
            .map(|p| u64::from_le_bytes(p.try_into().unwrap()))
            .collect();
        let words_len = offs[3] as usize;
        let mut rng = crate::test_rng::Rng::new(99);
        let mut words = vec![0u32; words_len];
        for br in 0..3 {
            let rp = rate_params(u32::from(rates[br])).unwrap();
            let base = offs[br] as usize;
            for tile in 0..64 {
                let mut syms = [0u32; 256];
                for s in &mut syms {
                    *s = rng.less_than(1 << 10);
                }
                let off = base + tile * rp.tile_words as usize;
                pack_tile_symbols(
                    &syms,
                    u32::from(rates[br]),
                    &mut words[off..][..rp.tile_words as usize],
                )
                .unwrap();
            }
        }
        let scales: Vec<u16> = (0..3)
            .map(|i| f64_of_f16_rounded(0.5 + i as f64 * 0.25))
            .collect();
        let su: Vec<u16> = (0..128)
            .map(|i| f64_of_f16_rounded(0.5 + (i % 5) as f64 * 0.125))
            .collect();
        let sv: Vec<u16> = (0..384)
            .map(|i| f64_of_f16_rounded(0.5 + (i % 3) as f64 * 0.25))
            .collect();
        let x: Vec<f32> = (0..128)
            .map(|_| ((rng.less_than(2001) as f64 - 1000.0) / 1000.0) as f32)
            .collect();
        let mut y = vec![0f64; 384];
        matvec_ref_mixed(
            &words,
            &scales,
            r,
            c,
            &rates,
            &offs,
            &info.lut_fp16,
            Some(&su),
            Some(&sv),
            &x,
            &mut y,
        )
        .unwrap();
        let mut w = vec![0f64; 384 * 128];
        dequantize_mixed(
            &words,
            &scales,
            r,
            c,
            &rates,
            &offs,
            &info.lut_fp16,
            Some(&su),
            Some(&sv),
            &mut w,
        )
        .unwrap();
        for row in 0..384 {
            let dot: f64 = (0..128)
                .map(|col| w[row * 128 + col] * f64::from(x[col]))
                .sum();
            assert!(
                (dot - y[row]).abs() < 1e-11,
                "row {row}: {dot} vs {}",
                y[row]
            );
        }
    }

    /// The three activation modes against their formulas
    /// (tfq5_mixed.zig:356).
    #[test]
    fn the_activation_modes_match_their_formulas() {
        let (g, u) = (1.5f64, -0.5f64);
        assert!(
            (moe_activate_f64(g, u, MoeActMode::SwigluPlain, 0.0, 0.0)
                - (g / (1.0 + (-g).exp()) * u))
                .abs()
                < 1e-15
        );
        let lim = 1.0f64;
        let gv = g.min(lim);
        let uv = u.max(-lim).min(lim);
        assert_eq!(
            moe_activate_f64(g, u, MoeActMode::SwigluClamp, 1.0, 0.0),
            (gv / (1.0 + (-gv).exp())) * uv
        );
        // a zero limit leaves the values alone
        assert_eq!(
            moe_activate_f64(g, u, MoeActMode::SwigluClamp, 0.0, 0.0),
            moe_activate_f64(g, u, MoeActMode::SwigluPlain, 0.0, 0.0)
        );
        let raw = round_bf16_f64(g);
        let want = (2.0 * (raw / 2.0).tanh() * (1.0 / (1.0 + (-raw).exp())))
            * (2.0 * (round_bf16_f64(u) / 2.0).tanh());
        assert_eq!(
            moe_activate_f64(g, u, MoeActMode::SwigluSoftcap, 2.0, 2.0),
            want
        );
    }

    /// One expert's three projections with nonzero words, scales and su/sv.
    fn random_moe_shard(rng: &mut crate::test_rng::Rng) -> Vec<u8> {
        use crate::tfq5_fixtures::{put_u32, put_u64, write_meta};
        use crate::tfq5_format::{
            ALIGN_16K, FLAG_HAS_SU, FLAG_HAS_SV, FORMAT_VERSION, MAGIC_TFP5, pack_tile_symbols,
        };
        let words = 1536u64;
        let off_meta = 64u64;
        let off_scales = ALIGN_16K as u64;
        let off_su_sv = ALIGN_16K as u64 * 2;
        let off_weights = ALIGN_16K as u64 * 3;
        let mut buf = vec![0u8; (off_weights + 3 * words * 4) as usize];
        put_u32(&mut buf, 0, MAGIC_TFP5);
        put_u32(&mut buf, 4, FORMAT_VERSION);
        put_u32(&mut buf, 8, 3);
        put_u64(&mut buf, 16, off_meta);
        put_u64(&mut buf, 24, off_scales);
        put_u64(&mut buf, 32, off_su_sv);
        put_u64(&mut buf, 40, off_weights);
        put_u64(&mut buf, 48, 3);
        put_u64(&mut buf, 56, 3 * words);
        let mut all_words = vec![0u32; 3 * words as usize];
        for i in 0..3 {
            for tile in 0..64 {
                let mut syms = [0u32; 256];
                for s in &mut syms {
                    *s = rng.less_than(1 << 10);
                }
                let at = i * words as usize + tile * 24;
                pack_tile_symbols(&syms, 6, &mut all_words[at..][..24]).unwrap();
            }
        }
        for (i, w) in all_words.iter().enumerate() {
            buf[off_weights as usize + i * 4..][..4].copy_from_slice(&w.to_le_bytes());
        }
        for i in 0..3 {
            let s =
                crate::exl3_format::f64_of_f16_rounded(0.25 + rng.less_than(100) as f64 / 100.0);
            buf[off_scales as usize + i * 2..][..2].copy_from_slice(&s.to_le_bytes());
        }
        for i in 0..3 * 256 {
            let s = crate::exl3_format::f64_of_f16_rounded(0.5 + rng.less_than(100) as f64 / 100.0);
            buf[off_su_sv as usize + i * 2..][..2].copy_from_slice(&s.to_le_bytes());
        }
        for i in 0..3 {
            let mut name = [0u8; 56];
            let head = b"e0.";
            name[..head.len()].copy_from_slice(head);
            let leaf: &[u8] = [b"gate".as_slice(), b"up", b"down"][i];
            name[head.len()..head.len() + leaf.len()].copy_from_slice(leaf);
            let start = off_weights as usize + i * words as usize * 4;
            let m = Tfp5TensorMeta {
                name,
                r: 128,
                c: 128,
                orig_r: 128,
                orig_c: 128,
                rate_x2: 6,
                flags: FLAG_HAS_SU | FLAG_HAS_SV,
                sc_off: i as u32,
                su_off: i as u32 * 256,
                sv_off: i as u32 * 256 + 128,
                word_off: i as u64 * words,
                word_count: words,
                weight_xxh64: crate::xxhash64::hash(0, &buf[start..][..words as usize * 4]),
                ..Tfp5TensorMeta::default()
            };
            write_meta(&mut buf, off_meta as usize + 128 * i, &m);
        }
        buf
    }

    /// One expert's reference equals the dense path composed by hand:
    /// gate and up projections, the activation, then the down projection
    /// (tfq5_mixed.zig:382).
    #[test]
    fn the_expert_reference_matches_the_dense_path() {
        use crate::tfq5_format::{
            build_canonical_pwv5, dequantize_matrix, validate_pwv5_tables, validate_tfp5_shard,
        };
        let lut = validate_pwv5_tables(&build_canonical_pwv5())
            .unwrap()
            .lut_fp16;
        let mut rng = crate::test_rng::Rng::new(0x5446_5135);
        let buf = random_moe_shard(&mut rng);
        let shard = validate_tfp5_shard(&buf).unwrap();
        let em = build_moe_metas(&shard, 1, 128, 128, 0, 1).unwrap()[0];
        let h = shard.header();
        let bytes = shard.bytes();
        let halves = |off: usize, n: usize| -> Vec<u16> {
            bytes[off..][..n * 2]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let words: Vec<u32> = bytes[h.off_weights as usize..][..3 * 1536 * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let scales = halves(h.off_scales as usize, 3);
        let su_sv = halves(h.off_su_sv as usize, 3 * 256);
        let x: Vec<f32> = (0..128)
            .map(|_| ((rng.less_than(2001) as f64 - 1000.0) / 1000.0) as f32)
            .collect();
        let mut got = vec![0f64; 128];
        moe_expert_ref(
            &words,
            &scales,
            &su_sv,
            &em,
            128,
            128,
            &lut,
            &x,
            MoeActMode::SwigluPlain,
            0.0,
            0.0,
            &mut got,
        )
        .unwrap();

        let project = |which: usize, su: &[u16], sv: &[u16]| -> Vec<f64> {
            let mut w = vec![0f64; 128 * 128];
            dequantize_matrix(
                &words[which * 1536..][..1536],
                &scales[which..which + 1],
                128,
                128,
                6,
                &lut,
                Some(su),
                Some(sv),
                &mut w,
            )
            .unwrap();
            (0..128)
                .map(|r| (0..128).map(|c| w[r * 128 + c] * f64::from(x[c])).sum())
                .collect()
        };
        let g = project(0, &su_sv[0..128], &su_sv[128..256]);
        let u = project(1, &su_sv[256..384], &su_sv[384..512]);
        let act: Vec<f32> = (0..128)
            .map(|i| moe_activate_f64(g[i], u[i], MoeActMode::SwigluPlain, 0.0, 0.0) as f32)
            .collect();
        let mut wd = vec![0f64; 128 * 128];
        dequantize_matrix(
            &words[2 * 1536..][..1536],
            &scales[2..3],
            128,
            128,
            6,
            &lut,
            Some(&su_sv[512..640]),
            Some(&su_sv[640..768]),
            &mut wd,
        )
        .unwrap();
        for r in 0..128 {
            let want: f64 = (0..128).map(|c| wd[r * 128 + c] * f64::from(act[c])).sum();
            assert!(
                (got[r] - want).abs() < 1e-9,
                "row {r}: {} vs {want}",
                got[r]
            );
        }
    }
}
